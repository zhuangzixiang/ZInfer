// ============================================================================
// metal_backend.hpp — Metal 后端内部接口(znn_internal 经此调用)
//
// 职责: 设备/命令队列/缓冲管理 + 管线(MSL 运行时编译) + 算子内核工厂。
// 未编入(ZNN_METAL 未定义)时算子槽位为 nullptr, 派发器透明回落 CPU。
// 实现: metal_device.mm / metal_kernels.mm(Objective-C++, 仅 APPLE 编译;
// MSL 着色器以源码字符串内嵌, 由 Metal 驱动运行时编译 —— 与 Vulkan 的
// 构建期 SPIR-V 不同, 这是 Metal 官方推荐路径, 无离线工具依赖)。
// ============================================================================
#pragma once
#include <cstddef>
#include <cstdint>

namespace znn {
class Tensor;
struct KernelContext;
template <class T> struct Span;

namespace metal_backend {

// ---- 设备管理 ----
bool   available();
void*  alloc(size_t bytes);
void   free(void* p);
void   memset0(void* p, size_t bytes);
void   fill_f32(void* p, size_t count, float value);
void   copy_host_to_device(void* dst, const void* src, size_t bytes);
void   copy_device_to_host(void* dst, const void* src, size_t bytes);
void   copy_device_to_host_off(void* dst, const void* src, size_t soff,
                               size_t bytes);
void   copy_device_to_device(void* dst, const void* src, size_t bytes);
bool   cvpixelbuffer_size(const void* pixel_buffer, int& width, int& height);
void   from_cvpixelbuffer(const void* pixel_buffer, void* dst,
                          int width, int height, int format);

void layer_norm_silu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);

// ---- 算子内核(MSL 见 metal_kernels.mm 内嵌字符串) ----
void add_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void sub_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void mul_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void div_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void neg_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void exp_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void log_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void sqrt_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void relu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void gelu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void sigmoid_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void tanh_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void silu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void leaky_relu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void prelu_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void matmul_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void linear_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void softmax_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void upsample2x_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void pixel_shuffle_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void sum_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void mean_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void unary_bwd_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);

// ---- 直连内核(梯度规则/内部拷贝/优化器经 backend_slots 宏调用) ----
void grad_bcast_metal(const Tensor& g, Tensor& out, long long total, int rank,
                      const long long* dims, const long long* eff, float scale);
void strided_copy_metal(const Tensor& src, Tensor& dst, int rank,
                        const long long* ss, const long long* ds,
                        const long long* sh, long long total);
void strided_copy_raw_mt(const void* src, uint64_t soff, void* dst, uint64_t doff,
                         int rank, const long long* ss, const long long* ds,
                         const long long* sh, long long total);
void sgd_step_metal(const Tensor& p, const Tensor& g, const Tensor& vel,
                    long long n, float lr, float momentum, float wd);
void adam_step_metal(const Tensor& p, const Tensor& g, const Tensor& m,
                     const Tensor& v, long long n, float lr, float b1,
                     float b2, float eps, float wd, float decay, float bias1, float bias2);

// ---- SB2-SB4: 布局/生成/归一化/损失/卷积/池化/注意力 ----
void reshape_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void transpose_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void permute_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void slice_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void cat_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void stack_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void arange_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void randn_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void embedding_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void layer_norm_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void batch_norm2d_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void cross_entropy_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void mse_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void conv2d_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void max_pool2d_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void avg_pool2d_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
void attention_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*>, const void*);
// 梯度直连(梯度规则经 backend_slots 宏调用)
void conv2d_grad_metal(const Tensor& x, const Tensor& w, const Tensor& g,
                       Tensor& dx, Tensor& dw, const void* options);
void max_pool_grad_metal(const Tensor& x, const Tensor& g, Tensor& dx,
                         const void* options);
void avg_pool_grad_metal(const Tensor& x, const Tensor& g, Tensor& dx,
                         const void* options);
void embedding_grad_metal(const Tensor& g, const Tensor& idx, Tensor& dw);

} // namespace metal_backend
} // namespace znn
