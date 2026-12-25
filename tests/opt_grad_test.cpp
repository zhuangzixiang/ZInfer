// CPU/CUDA gradient checks for the training fast paths used by NAFNet deblur.
#include "znn.hpp"
#include <cmath>
#include <cstdio>
using namespace znn;

static float max_diff(const Tensor& a, const Tensor& b) {
    float md = 0.f;
    const int64_t n = a.numel();
    for (int64_t i = 0; i < n; ++i) {
        const float d = std::fabs(a.data<float>()[i] - b.data<float>()[i]);
        md = md < d ? d : md;
    }
    return md;
}

static bool check_1x1(int N, int C, int H, int W, int O, unsigned seed) {
    Conv2dOptions o;
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor w = Tensor::randn({O, C, 1, 1}, seed + 1);
    Tensor g = Tensor::randn({N, O, H, W}, seed + 2);

    Tensor xc = x.clone(), wc = w.clone(), gc = g.clone();
    xc.requires_grad(true);
    wc.requires_grad(true);
    Tensor yc = Tensor::conv2d(xc, wc, o);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor wg = w.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    wg.requires_grad(true);
    Tensor yg = Tensor::conv2d(xg, wg, o);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float dw = max_diff(wc.grad(), wg.grad().to_device(Device::CPU));
    std::printf("1x1 N=%d C=%d %dx%d O=%d  dx_max=%.6g dw_max=%.6g\n",
                N, C, H, W, O, dx, dw);
    // cuBLAS SGEMM vs CPU reference: the large-N dW case is ~1.07e-4
    // absolute on this shape; keep the same tolerance as the original
    // 1x1 conv test (dx 1e-4, dw 2e-4).
    return dx < 1e-4f && dw < 2e-4f;
}

static bool check_bias_add() {
    const int N = 2, C = 8, H = 4, W = 4;
    Tensor x = Tensor::randn({N, C, H, W}, 300);
    Tensor b = Tensor::randn({1, C, 1, 1}, 301);
    Tensor g = Tensor::randn({N, C, H, W}, 302);

    Tensor xc = x.clone(), bc = b.clone(), gc = g.clone();
    xc.requires_grad(true);
    bc.requires_grad(true);
    Tensor yc = Tensor::add(xc, bc);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor bg = b.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    bg.requires_grad(true);
    Tensor yg = Tensor::add(xg, bg);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float db = max_diff(bc.grad(), bg.grad().to_device(Device::CPU));
    std::printf("bias-add dx_max=%.6g db_max=%.6g\n", dx, db);
    return dx < 1e-4f && db < 1e-4f;
}

static bool check_simple_gate(int N, int C, int H, int W, unsigned seed) {
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor g = Tensor::randn({N, C / 2, H, W}, seed + 1);
    Tensor xc = x.clone(), gc = g.clone();
    xc.requires_grad(true);
    Tensor yc = Tensor::simple_gate(xc);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    Tensor yg = Tensor::simple_gate(xg);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    std::printf("simple_gate N=%d C=%d %dx%d  dx_max=%.6g\n",
                N, C, H, W, dx);
    return dx < 1e-5f;
}

static bool check_mul_channel(int N, int C, int H, int W, bool per_batch,
                              bool channel_first, unsigned seed) {
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor b = Tensor::randn({per_batch ? (int64_t)N : 1, C, 1, 1}, seed + 1);
    Tensor g = Tensor::randn({N, C, H, W}, seed + 2);

    Tensor xc = x.clone(), bc = b.clone(), gc = g.clone();
    xc.requires_grad(true);
    bc.requires_grad(true);
    Tensor yc = channel_first ? Tensor::mul(bc, xc) : Tensor::mul(xc, bc);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor bg = b.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    bg.requires_grad(true);
    Tensor yg = channel_first ? Tensor::mul(bg, xg) : Tensor::mul(xg, bg);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float db = max_diff(bc.grad(), bg.grad().to_device(Device::CPU));
    std::printf("mul-channel N=%d C=%d per_batch=%d first=%d dx=%.6g db=%.6g\n",
                N, C, int(per_batch), int(channel_first), dx, db);
    return dx < 2e-4f && db < 2e-4f;
}

static bool check_conv_bias(int N, int C, int H, int W, int O, unsigned seed) {
    Conv2dOptions o;
    o.pad = Shape{1, 1};
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor w = Tensor::randn({O, C, 3, 3}, seed + 1);
    Tensor b = Tensor::randn({O}, seed + 2);
    Tensor g = Tensor::randn({N, O, H, W}, seed + 3);

    Tensor xc = x.clone(), wc = w.clone(), bc = b.clone(), gc = g.clone();
    xc.requires_grad(true);
    wc.requires_grad(true);
    bc.requires_grad(true);
    Tensor yc = Tensor::conv2d(xc, wc, bc, o);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor wg = w.clone().to_device(Device::CUDA);
    Tensor bg = b.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    wg.requires_grad(true);
    bg.requires_grad(true);
    Tensor yg = Tensor::conv2d(xg, wg, bg, o);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float dw = max_diff(wc.grad(), wg.grad().to_device(Device::CPU));
    const float db = max_diff(bc.grad(), bg.grad().to_device(Device::CPU));
    std::printf("conv-bias N=%d C=%d O=%d  dx_max=%.6g dw_max=%.6g db_max=%.6g\n",
                N, C, O, dx, dw, db);
    return dx < 2e-4f && dw < 2e-4f && db < 2e-4f;
}

static bool check_ln(int N, int C, int H, int W, unsigned seed) {
    const double eps = 1e-6;
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor w = Tensor::randn({C}, seed + 1);
    Tensor b = Tensor::randn({C}, seed + 2);
    Tensor g = Tensor::randn({N, C, H, W}, seed + 3);

    Tensor xc = x.clone(), wc = w.clone(), bc = b.clone(), gc = g.clone();
    xc.requires_grad(true);
    wc.requires_grad(true);
    bc.requires_grad(true);
    Tensor yc = Tensor::layer_norm(xc, wc, bc, eps, 1);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor wg = w.clone().to_device(Device::CUDA);
    Tensor bg = b.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    wg.requires_grad(true);
    bg.requires_grad(true);
    Tensor yg = Tensor::layer_norm(xg, wg, bg, eps, 1);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float dw = max_diff(wc.grad(), wg.grad().to_device(Device::CPU));
    const float db = max_diff(bc.grad(), bg.grad().to_device(Device::CPU));
    std::printf("LN N=%d C=%d %dx%d  dx_max=%.6g dgamma_max=%.6g dbeta_max=%.6g\n",
                N, C, H, W, dx, dw, db);
    return dx < 1e-4f && dw < 1e-4f && db < 1e-4f;
}

static bool check_depthwise(int N, int C, int H, int W, unsigned seed) {
    Conv2dOptions o;
    o.pad = Shape{1, 1};
    o.groups = C;
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor w = Tensor::randn({C, 1, 3, 3}, seed + 1);
    Tensor g = Tensor::randn({N, C, H, W}, seed + 2);

    Tensor xc = x.clone(), wc = w.clone(), gc = g.clone();
    xc.requires_grad(true);
    wc.requires_grad(true);
    Tensor yc = Tensor::conv2d(xc, wc, o);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor wg = w.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    wg.requires_grad(true);
    Tensor yg = Tensor::conv2d(xg, wg, o);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float dw = max_diff(wc.grad(), wg.grad().to_device(Device::CPU));
    std::printf("depthwise N=%d C=%d %dx%d  dx_max=%.6g dw_max=%.6g\n",
                N, C, H, W, dx, dw);
    return dx < 1e-4f && dw < 1e-4f;
}

static bool check_down(int N, int C, int H, int W, unsigned seed) {
    Conv2dOptions o;
    o.pad = Shape{0, 0};
    o.stride = Shape{2, 2};
    const int O = C * 2;
    Tensor x = Tensor::randn({N, C, H, W}, seed);
    Tensor w = Tensor::randn({O, C, 2, 2}, seed + 1);
    Tensor g = Tensor::randn({N, O, H / 2, W / 2}, seed + 2);

    Tensor xc = x.clone(), wc = w.clone(), gc = g.clone();
    xc.requires_grad(true);
    wc.requires_grad(true);
    Tensor yc = Tensor::conv2d(xc, wc, o);
    Tensor lc = Tensor::sum(Tensor::mul(yc, gc).flatten(), -1);
    lc.backward();

    Tensor xg = x.clone().to_device(Device::CUDA);
    Tensor wg = w.clone().to_device(Device::CUDA);
    Tensor gg = g.to_device(Device::CUDA);
    xg.requires_grad(true);
    wg.requires_grad(true);
    Tensor yg = Tensor::conv2d(xg, wg, o);
    Tensor lg = Tensor::sum(Tensor::mul(yg, gg).flatten(), -1);
    lg.backward();

    const float dx = max_diff(xc.grad(), xg.grad().to_device(Device::CPU));
    const float dw = max_diff(wc.grad(), wg.grad().to_device(Device::CPU));
    std::printf("down N=%d C=%d %dx%d  dx_max=%.6g dw_max=%.6g\n",
                N, C, H, W, dx, dw);
    return dx < 1e-4f && dw < 1e-4f;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!Runtime::device_available(Device::CUDA)) {
        std::printf("CUDA unavailable; skip optimized gradient tests\n");
        return 0;
    }
    bool ok = true;
    try {
        ok = check_1x1(2, 16, 8, 8, 12, 100) && ok;
        ok = check_1x1(4, 64, 16, 16, 64, 200) && ok;
        ok = check_bias_add() && ok;
        ok = check_simple_gate(2, 16, 8, 8, 310) && ok;
        ok = check_simple_gate(4, 64, 16, 16, 315) && ok;
        ok = check_mul_channel(2, 8, 8, 8, false, false, 320) && ok;
        ok = check_mul_channel(2, 8, 8, 8, true, false, 325) && ok;
        ok = check_mul_channel(2, 8, 8, 8, false, true, 330) && ok;
        ok = check_mul_channel(2, 8, 8, 8, true, true, 335) && ok;
        ok = check_conv_bias(2, 8, 8, 8, 12, 350) && ok;
        ok = check_conv_bias(2, 32, 16, 16, 32, 375) && ok;
        ok = check_ln(2, 32, 8, 8, 300) && ok;
        ok = check_ln(2, 64, 16, 16, 400) && ok;
        ok = check_ln(2, 256, 8, 8, 500) && ok;
        ok = check_depthwise(2, 8, 8, 8, 600) && ok;
        ok = check_depthwise(2, 32, 16, 16, 700) && ok;
        ok = check_down(2, 8, 8, 8, 800) && ok;
        ok = check_down(2, 32, 16, 16, 900) && ok;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 3;
    }
    return ok ? 0 : 1;
}
