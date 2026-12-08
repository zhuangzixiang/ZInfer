// attention: scaled_dot_product_attention(q,k,v: [B,H,L,D]);
// 前向 = CPU 朴素 / CUDA 两遍内核; 反向 = 算子组合(自动走当前后端)
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#include "backends/onednn/onednn.hpp"
#include "cpu_parallel.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

namespace znn {

extern const Operator g_attention_operator;

struct AttentionOptions {
    bool causal;               // true: 屏蔽未来位置(i < j 的注意力置 -inf)
};

static void attention_infer(Span<const TensorMeta*> in, const void*,
                            ShapeList& outs) {
    for (size_t i = 1; i < in.size(); ++i) {
        if (!(*in[i]->shape == *in[0]->shape)) {
            throw std::runtime_error("znn: attention expects same-shape q/k/v");
        }
    }
    outs.push_back(*in[0]->shape);
}

// ---- CPU 参考内核(朴素) ----
// C = scale · A × op(B): at=true 转 A, bt=true 转 B(attention 需要 × K^T)
static void gemm(const float* a, const float* b, float* c,
                 int64_t M, int64_t K, int64_t N, float scale, bool at, bool bt) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.f;
            for (int64_t k = 0; k < K; ++k) {
                acc += (at ? a[k * M + m] : a[m * K + k])
                     * (bt ? b[n * K + k] : b[k * N + n]);
            }
            c[m * N + n] = acc * scale;
        }
    }
}

static void attention_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                          const void* options) {
    const AttentionOptions* oc = static_cast<const AttentionOptions*>(options);
    const Tensor& q = *in[0];
    const Tensor& k = *in[1];
    const Tensor& v = *in[2];
    Tensor& y = *out[0];
    const int64_t B = q.size(0), H = q.size(1), L = q.size(2), D = q.size(3);
    // 小 attention 受 Eigen 线程调度开销主导，保留紧凑 reference 循环；
    // 大矩阵才进入 Eigen GEMM 路径。
    if (L * L * D < 2 * 1024 * 1024) {
        KernelContext ref_ctx{Device::CPU, nullptr};
        attention_ref(ref_ctx, in, out, options);
        return;
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    std::vector<float> s(static_cast<size_t>(L * L));
    std::vector<float> p(static_cast<size_t>(L * L));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            const float* qp = q.data<float>() + ((b * H + h) * L) * D;
            const float* kp = k.data<float>() + ((b * H + h) * L) * D;
            const float* vp = v.data<float>() + ((b * H + h) * L) * D;
            float* op = y.data<float>() + ((b * H + h) * L) * D;
            gemm(qp, kp, s.data(), L, D, L, scale, false, true);   // S = Q @ K^T
            if (oc->causal) {
                for (int64_t i = 0; i < L; ++i)
                    for (int64_t j = i + 1; j < L; ++j)
                        s[i * L + j] = -3.4e38f;
            }
            for (int64_t i = 0; i < L; ++i) {                    // 行 softmax
                float m = s[i * L];
                for (int64_t j = 1; j < L; ++j) m = m < s[i * L + j] ? s[i * L + j] : m;
                float z = 0.f;
                for (int64_t j = 0; j < L; ++j) {
                    p[i * L + j] = expf(s[i * L + j] - m);
                    z += p[i * L + j];
                }
                for (int64_t j = 0; j < L; ++j) p[i * L + j] /= z;
            }
            gemm(p.data(), vp, op, L, L, D, 1.f, false, false);     // O = P @ V
        }
    }
}

// CPU 快速路径: 保留逐行 softmax 与 causal 语义, 两次 dense 乘法优先交
// oneDNN sgemm(线程化优化内核, 大 L 下数倍于单核 Eigen), 库不可用时回落 Eigen。
// reference 内核仍保留用于对拍和强制参考模式。
static void attention_cpu(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                          const void* options) {
    const AttentionOptions* oc = static_cast<const AttentionOptions*>(options);
    const Tensor& q = *in[0];
    const Tensor& k = *in[1];
    const Tensor& v = *in[2];
    Tensor& y = *out[0];
    const int64_t B = q.size(0), H = q.size(1), L = q.size(2), D = q.size(3);
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    std::vector<float> s(static_cast<size_t>(L * L));
    std::vector<float> p(static_cast<size_t>(L * L));
    using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            const float* qp = q.data<float>() + ((b * H + h) * L) * D;
            const float* kp = k.data<float>() + ((b * H + h) * L) * D;
            const float* vp = v.data<float>() + ((b * H + h) * L) * D;
            float* op = y.data<float>() + ((b * H + h) * L) * D;
            // S = Q @ K^T(行主序 ld=D; trans_b=true 把 [L,D] 的 K 用作 [D,L])
            if (!onednn::gemm(qp, int(D), kp, int(D), s.data(), int(L), int(L), int(L),
                              int(D), true)) {
                Eigen::Map<const Matrix> Q(qp, L, D);
                Eigen::Map<const Matrix> K(kp, L, D);
                Eigen::Map<Matrix> S(s.data(), L, L);
                S.noalias() = Q * K.transpose();
            }
            if (oc->causal) {
                for (int64_t i = 0; i < L; ++i)
                    for (int64_t j = i + 1; j < L; ++j)
                        s[i * L + j] = -3.4e38f;
            }
            // 缩放并入行 softmax(免单独一遍); 行间独立, 大 L 时并行
            const int at = cpu_workers(L * L * 4, L);
            #pragma omp parallel for num_threads(at) if(at > 1)
            for (int64_t i = 0; i < L; ++i) {
                float m = -3.4e38f;
                for (int64_t j = 0; j < L; ++j) {
                    s[i * L + j] *= scale;
                    m = std::max(m, s[i * L + j]);
                }
                float z = 0.f;
                for (int64_t j = 0; j < L; ++j) {
                    p[i * L + j] = std::exp(s[i * L + j] - m);
                    z += p[i * L + j];
                }
                const float inv = 1.f / z;
                for (int64_t j = 0; j < L; ++j) p[i * L + j] *= inv;
            }
            // O = P @ V
            if (!onednn::gemm(p.data(), int(L), vp, int(D), op, int(D), int(L), int(D),
                              int(L), false)) {
                Eigen::Map<const Matrix> P(p.data(), L, L);
                Eigen::Map<const Matrix> V(vp, L, D);
                Eigen::Map<Matrix> O(op, L, D);
                O.noalias() = P * V;
            }
        }
    }
}

// ---- 反向: 全算子组合(matmul/softmax/mul/sub/sum), 自动走当前后端 ----
static void attention_grad(BackwardContext& c) {
    const Tensor& q = *c.saved_inputs[0];
    const Tensor& k = *c.saved_inputs[1];
    const Tensor& v = *c.saved_inputs[2];
    const Tensor& g = *c.grad_outputs[0];
    const int64_t B = q.size(0), H = q.size(1), L = q.size(2), D = q.size(3);
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    const Device dev = q.device();
    const int64_t BH = B * H;
    Tensor dQ = Tensor::zeros(q.shape(), DType::F32, dev);
    Tensor dK = Tensor::zeros(k.shape(), DType::F32, dev);
    Tensor dV = Tensor::zeros(v.shape(), DType::F32, dev);
    Tensor sc_t = Tensor::full(Shape{}, scale, DType::F32, dev);
    for (int64_t bh = 0; bh < BH; ++bh) {
        const int64_t b = bh / H, h = bh % H;
        Tensor qh = q.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor kh = k.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor vh = v.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor gh = g.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor S = Tensor::mul(Tensor::matmul(qh, kh.transpose(0, 1)), sc_t);
        if (static_cast<const AttentionOptions*>(c.options)->causal) {
            // causal mask 与前向保持一致；未来位置的梯度必须为零。
            Tensor mask = Tensor::zeros({L, L}, DType::F32, dev);
            float* mp = mask.data<float>();
            for (int64_t i = 0; i < L; ++i)
                for (int64_t j = i + 1; j < L; ++j)
                    mp[i * L + j] = -3.4e38f;
            S = Tensor::add(S, mask);
        }
        Tensor P = Activator::softmax(S);
        Tensor dVh = Tensor::matmul(P.transpose(0, 1), gh);      // dV = P^T @ dO
        Tensor dPh = Tensor::matmul(gh, vh.transpose(0, 1));     // dP = dO @ V^T
        Tensor dot = Tensor::sum(Tensor::mul(dPh, P), 1, true);  // softmax 反传
        Tensor dSh = Tensor::mul(P, Tensor::sub(dPh, dot));
        Tensor dQh = Tensor::mul(Tensor::matmul(dSh, kh), sc_t);     // dQ = dS @ K·scale
        Tensor dKh = Tensor::mul(Tensor::matmul(dSh.transpose(0, 1), qh), sc_t);
        Tensor dQslot = dQ.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor dKslot = dK.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        Tensor dVslot = dV.slice(0, b, b+1).slice(1, h, h+1).reshape(Shape{L, D});
        impl::copy_view_to(dQh, dQslot);
        impl::copy_view_to(dKh, dKslot);
        impl::copy_view_to(dVh, dVslot);
    }
    *c.grad_inputs[0] = dQ;
    *c.grad_inputs[1] = dK;
    *c.grad_inputs[2] = dV;
}

const Operator g_attention_operator = {
    "attention",
    attention_infer,
    attention_grad,
    attention_ref,
    {attention_cpu, ZNN_CUDA_K(attention_cuda), ZNN_METAL_K(attention_metal), ZNN_VULKAN_K(attention_vulkan)},
    sizeof(AttentionOptions),
};

Tensor Tensor::attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    // 各后端内核按紧凑 [B,H,L,D] 行主序索引; 非连续视图(如 transpose 产物)
    // 先材料化(clone 参与建图, 梯度透传回原张量)。
    Tensor qc = q.is_contiguous() ? q : q.clone();
    Tensor kc = k.is_contiguous() ? k : k.clone();
    Tensor vc = v.is_contiguous() ? v : v.clone();
    const AttentionOptions o{causal};
    const Tensor* ins[3] = {&qc, &kc, &vc};
    return OpDispatcher::instance().run(&g_attention_operator,
                                        Span<const Tensor*>(ins, 3), &o);
}

} // namespace znn
