// conv2d 的 Eigen 快速内核(kernels[CPU] 槽位): im2col + Eigen GEMM;
// 与 ref 的数值一致性由对拍测试保证(朴素路径见 conv2d.cpp)
// bias + 尾部激活: oneDNN 成功时经 post_ops 进内核; 回退路径一遍补齐。
#include "shared.hpp"
#include <cmath>
#include <Eigen/Dense>
#include <vector>

namespace znn {

// conv2d.cpp 中的朴素参考实现(回退与对拍共用)
void conv2d_naive(KernelContext& ctx, Span<const Tensor*> in,
                  Span<Tensor*> out, const void* options);

namespace {
// 尾部偏置+激活一遍写出(回退路径; 与内核语义一致: 先偏置后激活)
void conv_epilogue(Tensor& y, const Tensor* bias, ConvActivation act) {
    if (!bias && act == ConvActivation::None) return;
    const int64_t O = y.size(1), plane = y.size(2) * y.size(3), n = y.numel();
    float* yp = y.data<float>();
    const float* bp = bias ? bias->data<float>() : nullptr;
    #pragma omp parallel for if(n > 65536)
    for (int64_t i = 0; i < n; ++i) {
        float v = yp[i] + (bp ? bp[(i / plane) % O] : 0.f);
        yp[i] = act == ConvActivation::Relu ? (v > 0.f ? v : 0.f)
               : act == ConvActivation::Silu ? v / (1.f + std::exp(-v)) : v;
    }
}
}

static void conv2d_eigen(KernelContext&, Span<const Tensor*> in,
                         Span<Tensor*> out, const void* options) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const Tensor& x = *in[0];
    const Tensor& w = *in[1];
    const Tensor* bias = in.size() > 2 ? in[2] : nullptr;
    Tensor& y = *out[0];
    const bool fast = x.is_contiguous() && w.is_contiguous() && y.is_contiguous();
    if (fast && onednn::conv2d(x, w, bias, y, *o)) return;
    if (!fast) {
        KernelContext c{Device::CPU, nullptr};
        conv2d_naive(c, in, out, options);
        return;
    }
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t O = w.size(0), KH = w.size(2), KW = w.size(3);
    const int64_t HO = y.size(2), WO = y.size(3);
    const int64_t G = o->groups;
    const int64_t Cg = C / G;                             // 每组输入通道
    const int64_t Og = O / G;                             // 每组输出通道
    using Mat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    float* yp = y.data<float>();
    if(KH==1 && KW==1 && o->stride[0]==1 && o->stride[1]==1 && o->pad[0]==0 && o->pad[1]==0) {
        for(int64_t n=0;n<N;++n) for(int64_t g=0;g<G;++g) {
            const float* a=wp+g*Og*Cg; const float* b=xp+(n*C+g*Cg)*H*W;
            float* dst=yp+(n*O+g*Og)*HO*WO;
            if(!onednn::gemm(a,int(Cg),b,int(H*W),dst,int(HO*WO),int(Og),int(HO*WO),int(Cg),false)) {
                Eigen::Map<Mat>(dst,Og,HO*WO).noalias()=Eigen::Map<const Mat>(a,Og,Cg)*Eigen::Map<const Mat>(b,Cg,H*W);
            }
        }
        conv_epilogue(y, bias, o->activation);
        return;
    }
    if(Cg==1 && Og==1) {
        #pragma omp parallel for if(N*C*HO*WO>4096)
        for(int64_t row=0;row<N*C*HO;++row) {
            const int64_t ho=row%HO,c=(row/HO)%C,n=row/(HO*C);
            for(int64_t wo=0;wo<WO;++wo) {
                float sum=0;
                for(int64_t ki=0;ki<KH;++ki) {const int64_t h=ho*o->stride[0]+ki*o->dilation[0]-o->pad[0];if(h<0||h>=H)continue;
                    for(int64_t kj=0;kj<KW;++kj) {const int64_t w=wo*o->stride[1]+kj*o->dilation[1]-o->pad[1];if(w>=0&&w<W)sum+=xp[((n*C+c)*H+h)*W+w]*wp[(c*KH+ki)*KW+kj];}}
                yp[row*WO+wo]=sum;
            }
        }
        conv_epilogue(y, bias, o->activation);
        return;
    }
    std::vector<float> col_buf(static_cast<size_t>(Cg * KH * KW * HO * WO));
    for (int64_t g = 0; g < G; ++g) {
    Eigen::Map<const Mat> w_row(wp + g * Og * Cg * KH * KW, Og, Cg * KH * KW);
    for (int64_t n = 0; n < N; ++n) {
        Eigen::Map<Mat> x_col(col_buf.data(), Cg * KH * KW, HO * WO);
        x_col.setZero();
        for (int64_t c = g * Cg; c < (g + 1) * Cg; ++c) {
            for (int64_t ki = 0; ki < KH; ++ki) {
                for (int64_t kj = 0; kj < KW; ++kj) {
                    const int64_t row = ((c - g * Cg) * KH + ki) * KW + kj;
                    for (int64_t ho = 0; ho < HO; ++ho) {
                        const int64_t i = ho * o->stride[0] + ki * o->dilation[0] - o->pad[0];
                        if (i < 0 || i >= H) continue;
                        for (int64_t wo = 0; wo < WO; ++wo) {
                            const int64_t j = wo * o->stride[1] + kj * o->dilation[1] - o->pad[1];
                            if (j < 0 || j >= W) continue;
                            x_col(row, ho * WO + wo) = xp[((n * C + c) * H + i) * W + j];
                        }
                    }
                }
            }
        }
        Eigen::Map<Mat> y_out(yp + n * O * HO * WO + g * Og * HO * WO, Og, HO * WO);
        y_out.noalias() = w_row * x_col;
    }
    }
    conv_epilogue(y, bias, o->activation);
}

KernelFunction conv2d_cpu_kernel() {
    return &conv2d_eigen;
}

} // namespace znn
