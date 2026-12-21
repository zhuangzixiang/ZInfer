// pixel_shuffle: 子像素重排(PixelShuffle)。y[N,C,H·r,W·r] 里 (h·r+i, w·r+j)
// 处取 x[N, C·r²+(i·r+j), h, w] —— Real-ESRGAN/NAFNet 上采样尾部的标准步骤。
// 动机: 无原生算子时经 reshape+3×transpose+reshape 组合降级, 每次转置都是
// 全量空间材料化(vggSR@256→1024 实测 ~48ms, 0.25GB/s 的不可向量化散射)。
// 单遍直写行主序: 每输出行聚合 r 个输入平面, r=4 时内层 16B 连续写。
// 梯度: 纯置换的伴随 = 逆映射, 经同一内核 inverse=1 复用。
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#include "cpu_parallel.hpp"

#include <omp.h>

namespace znn {

extern const Operator g_pixel_shuffle_operator;

struct PixelShufflePc { int64_t r; int32_t inverse; };

static void pixel_shuffle_infer(Span<const TensorMeta*> inputs, const void* options,
                                ShapeList& outs) {
    const auto* pc = static_cast<const PixelShufflePc*>(options);
    const Shape& s = *inputs[0]->shape;
    if (s.rank != 4 || pc->r < 1) {
        throw std::runtime_error("znn: pixel_shuffle expects 4-D NCHW and upscale >= 1");
    }
    Shape t = s;
    if (pc->inverse) {
        if (s.dims[2] % pc->r || s.dims[3] % pc->r) {
            throw std::runtime_error("znn: pixel_shuffle inverse needs H,W divisible by r");
        }
        t.dims[1] *= pc->r * pc->r;
        t.dims[2] /= pc->r;
        t.dims[3] /= pc->r;
    } else {
        if (s.dims[1] % (pc->r * pc->r)) {
            throw std::runtime_error("znn: pixel_shuffle channels not divisible by r^2");
        }
        t.dims[1] /= pc->r * pc->r;
        t.dims[2] *= pc->r;
        t.dims[3] *= pc->r;
    }
    outs.push_back(t);
}

static void pixel_shuffle_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                              const void* options) {
    const auto* pc = static_cast<const PixelShufflePc*>(options);
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xm;
    Tensor& y = *out[0];
    const int64_t r = pc->r;
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    if (!pc->inverse) {
        const int64_t N = x.size(0), Cr2 = x.size(1), C = Cr2 / (r * r),
                      H = x.size(2), W = x.size(3);
        const int64_t rows = N * C * H * r;        // 每行 = 一条输出行(W·r 元素)
        const int64_t plane = H * W;
#pragma omp parallel for schedule(static) num_threads(cpu_workers(x.numel(), rows))
        for (int64_t row = 0; row < rows; ++row) {
            const int64_t i = row % r, t0 = row / r;
            const int64_t h = t0 % H, t1 = t0 / H;
            const int64_t c = t1 % C, n = t1 / C;
            const float* base = xp + n * Cr2 * plane;
            float* dst = yp + row * W * r;
            for (int64_t w = 0; w < W; ++w)
                for (int64_t j = 0; j < r; ++j)
                    dst[w * r + j] = base[(c * r * r + i * r + j) * plane + h * W + w];
        }
    } else {
        const int64_t N = x.size(0), C = x.size(1), H = x.size(2) / r, W = x.size(3) / r;
        const int64_t Cr2 = C * r * r;
        const int64_t rows = N * Cr2 * H;          // 每行 = 一条 dx 行(W 元素)
        const int64_t Wr = W * r;
#pragma omp parallel for schedule(static) num_threads(cpu_workers(y.numel(), rows))
        for (int64_t row = 0; row < rows; ++row) {
            const int64_t h = row % H, t0 = row / H;
            const int64_t k = t0 % Cr2, n = t0 / Cr2;
            const int64_t c = k / (r * r), i = (k / r) % r, j = k % r;
            const float* base = xp + (n * C + c) * H * r * Wr;
            float* dst = yp + row * W;
            for (int64_t w = 0; w < W; ++w)
                dst[w] = base[(h * r + i) * Wr + w * r + j];
        }
    }
}

static void pixel_shuffle_grad(BackwardContext& c) {
    // 纯置换的伴随 = 逆置换(元素一一对应, 无归约项)
    const PixelShufflePc* pc = static_cast<const PixelShufflePc*>(c.options);
    const PixelShufflePc inv{pc->r, 1};
    const Tensor* ins[1] = {c.grad_outputs[0]};
    *c.grad_inputs[0] = OpDispatcher::instance().run(
        &g_pixel_shuffle_operator, Span<const Tensor*>(ins, 1), &inv);
}

const Operator g_pixel_shuffle_operator = {
    "pixel_shuffle",
    pixel_shuffle_infer,
    pixel_shuffle_grad,
    pixel_shuffle_ref,
    {pixel_shuffle_ref, ZNN_CUDA_K(pixel_shuffle_cuda), ZNN_METAL_K(pixel_shuffle_metal),
     ZNN_VULKAN_K(pixel_shuffle_vulkan)},
    sizeof(PixelShufflePc),
};

Tensor Tensor::pixel_shuffle(const Tensor& x, int64_t upscale) {
    const PixelShufflePc pc{upscale, 0};
    const Tensor* ins[1] = {&x};
    return OpDispatcher::instance().run(&g_pixel_shuffle_operator,
                                        Span<const Tensor*>(ins, 1), &pc);
}

} // namespace znn
