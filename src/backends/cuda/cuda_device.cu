// ============================================================================
// cuda_device.cu — CUDA 后端骨架(里程碑 2 起点)
//
// 职责: 设备内存与拷贝(经 cuda_backend 接口暴露) + 执行流管理。
// 编译条件: CMake ZNN_CUDA=ON 时进入构建(未开时该目录不参与编译)。
// 扩展路径(DESIGN §5.2): 新算子 = operators/foo.cu 填 kernels[CUDA] 槽位。
// ============================================================================
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdint>
#if defined(_WIN32)
#include <d3d11.h>
#include <cuda_d3d11_interop.h>
#endif
#include "backends/cuda/cuda_backend.hpp"

namespace znn {
namespace cuda_backend {

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("znn cuda: ") + what + " failed: "
                                 + cudaGetErrorString(err));
    }
}

// 示范内核: 逐元素 add(z = x + y); 后续算子按此模式填槽位
__global__ void add_kernel(const float* x, const float* y, float* z, long long n) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

// 统一执行流: 所有内核/分配/拷贝同流保序
cudaStream_t g_stream = nullptr;

void ensure_stream() {
    if (!g_stream) {
        check(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking), "stream create");
    }
}

} // namespace

bool available() {
    // 一次性探测并缓存: cudaSetDevice/cudaFree/pool 属性设置是一次性的上下文初始化,
    // 不在分配路径上反复进入
    static const bool ok = [] {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            return false;
        }
        cudaSetDevice(0);           // 显式初始化 CUDA 上下文(静态库必需)
        cudaFree(nullptr);          // 触发惰性上下文创建
        ensure_stream();
        // 默认内存池释放阈值设为最大: 空闲块留在池内复用, 免去每次
        // 分配的驱动级开销与 cudaFree 的隐式同步(与 kernel 同流, 有序即安全)
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess) {
            unsigned long long keep = ~0ull;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        }
        return true;
    }();
    return ok;
}

cuda_stream_raw stream() {
    ensure_stream();
    return cuda_stream_raw(g_stream);
}

void stream_synchronize() {
    if (g_stream) check(cudaStreamSynchronize(g_stream), "stream sync");
}

void* alloc(size_t bytes) {
    ensure_stream();
    void* p = nullptr;
    check(cudaMallocAsync(&p, bytes, g_stream), "cudaMallocAsync");
    return p;
}

void free(void* p) {
    if (!p) return;
    cudaFreeAsync(p, g_stream);                 // 析构路径不抛异常
}

void copy_host_to_device(void* dst, const void* src, size_t bytes) {
    ensure_stream();
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream), "h2d copy");
}

void copy_device_to_host(void* dst, const void* src, size_t bytes) {
    ensure_stream();
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream), "d2h copy");
    check(cudaStreamSynchronize(g_stream), "d2h sync");   // 同步拷贝语义保持
}

void copy_device_to_device(void* dst, const void* src, size_t bytes) {
    ensure_stream();
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream), "d2d copy");
}

void memset0(void* p, size_t bytes) {
    ensure_stream();
    check(cudaMemsetAsync(p, 0, bytes, g_stream), "memset0");
}
__global__ void fill_f32_k(float* p,size_t n,float value) {size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;if(i<n)p[i]=value;}
void fill_f32(void* p,size_t n,float value) {if(n){fill_f32_k<<<(unsigned)((n+255)/256),256,0,stream()>>>((float*)p,n,value);check(cudaGetLastError(),"fill_f32");}}

#if defined(_WIN32)
bool d3d11_texture_size(const void* texture_ptr, int& width, int& height) {
    if (!texture_ptr) return false;
    auto* texture = static_cast<ID3D11Texture2D*>(const_cast<void*>(texture_ptr));
    D3D11_TEXTURE2D_DESC desc = {};
    texture->GetDesc(&desc);
    if (desc.Width == 0 || desc.Height == 0) return false;
    width = static_cast<int>(desc.Width);
    height = static_cast<int>(desc.Height);
    return true;
}

__global__ void texture_to_tensor_kernel(cudaTextureObject_t src,
                                         void* dst,
                                         int width,
                                         int height,
                                         int target,
                                         int src_bgra,
                                         int src_float) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float4 q = tex2D<float4>(src,
                                   (static_cast<float>(x) + 0.5f) / static_cast<float>(width),
                                   (static_cast<float>(y) + 0.5f) / static_cast<float>(height));
    float c[4];
    if (src_bgra) {
        c[0] = q.z;
        c[1] = q.y;
        c[2] = q.x;
        c[3] = q.w;
    } else {
        c[0] = q.x;
        c[1] = q.y;
        c[2] = q.z;
        c[3] = q.w;
    }
    if (!src_float) {
        for (int i = 0; i < 4; ++i) {
            c[i] = rintf(c[i] * 255.0f);
        }
    }
    const int order = target % 4;
    const int component = target / 4;
    const bool target_rgb = (order == 0 || order == 2);
    const bool target_alpha = (order >= 2);
    float out[4];
    if (target_rgb) {
        out[0] = c[0];
        out[1] = c[1];
        out[2] = c[2];
        out[3] = c[3];
    } else {
        out[0] = c[2];
        out[1] = c[1];
        out[2] = c[0];
        out[3] = c[3];
    }
    const int channels = target_alpha ? 4 : 3;
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (int ch = 0; ch < channels; ++ch) {
        const size_t index = static_cast<size_t>(ch) * plane
                           + static_cast<size_t>(y) * static_cast<size_t>(width)
                           + static_cast<size_t>(x);
        if (component == 0) {
            float v = out[ch];
            v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
            static_cast<unsigned char*>(dst)[index] = static_cast<unsigned char>(lrintf(v));
        } else if (component == 1) {
            static_cast<int32_t*>(dst)[index] = static_cast<int32_t>(lrintf(out[ch]));
        } else {
            static_cast<float*>(dst)[index] = out[ch];
        }
    }
}

void from_d3d11_texture(const void* texture_ptr, void* dst,
                        int width, int height, int format) {
    if (!texture_ptr || !dst) throw std::runtime_error("znn cuda: empty D3D11 texture");
    auto* texture = static_cast<ID3D11Texture2D*>(const_cast<void*>(texture_ptr));
    D3D11_TEXTURE2D_DESC desc = {};
    texture->GetDesc(&desc);
    if (static_cast<int>(desc.Width) != width || static_cast<int>(desc.Height) != height) {
        throw std::runtime_error("znn cuda: D3D11 texture size mismatch");
    }
    bool src_bgra = false;
    bool src_float = false;
    switch (desc.Format) {
    case DXGI_FORMAT_B8G8R8A8_UNORM:
        src_bgra = true;
        break;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        src_bgra = false;
        break;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
        src_float = true;
        break;
    default:
        throw std::runtime_error("znn cuda: unsupported D3D11 texture format");
    }
    ensure_stream();
    ID3D11Device* d3d_device = nullptr;
    texture->GetDevice(&d3d_device);
    if (!d3d_device) throw std::runtime_error("znn cuda: D3D11 device unavailable");
    cudaGraphicsResource_t resource = nullptr;
    cudaTextureObject_t texture_object = 0;
    bool registered = false;
    bool mapped = false;
    auto cleanup = [&]() {
        if (texture_object) {
            cudaDestroyTextureObject(texture_object);
            texture_object = 0;
        }
        if (mapped && resource) {
            cudaGraphicsUnmapResources(1, &resource, stream());
            mapped = false;
        }
        if (registered && resource) {
            cudaGraphicsUnregisterResource(resource);
            resource = nullptr;
            registered = false;
        }
        if (d3d_device) {
            d3d_device->Release();
            d3d_device = nullptr;
        }
    };
    try {
        check(cudaGraphicsD3D11RegisterResource(&resource,
                                                static_cast<ID3D11Resource*>(texture),
                                                cudaGraphicsRegisterFlagsNone),
              "register D3D11 texture");
        registered = true;
        check(cudaGraphicsMapResources(1, &resource, stream()), "map D3D11 texture");
        mapped = true;
        cudaArray_t array = nullptr;
        check(cudaGraphicsSubResourceGetMappedArray(&array, resource, 0, 0),
              "map D3D11 array");
        cudaResourceDesc resource_desc = {};
        resource_desc.resType = cudaResourceTypeArray;
        resource_desc.res.array.array = array;
        cudaTextureDesc texture_desc = {};
        texture_desc.addressMode[0] = cudaAddressModeClamp;
        texture_desc.addressMode[1] = cudaAddressModeClamp;
        texture_desc.filterMode = cudaFilterModePoint;
        texture_desc.readMode = cudaReadModeNormalizedFloat;
        texture_desc.normalizedCoords = 1;
        check(cudaCreateTextureObject(&texture_object, &resource_desc, &texture_desc, nullptr),
              "create D3D11 texture object");
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);
        texture_to_tensor_kernel<<<grid, block, 0, stream()>>>(
            texture_object, dst, width, height, format, src_bgra ? 1 : 0, src_float ? 1 : 0);
        check(cudaGetLastError(), "texture conversion kernel");
        check(cudaStreamSynchronize(stream()), "texture conversion sync");
        cleanup();
        return;
    } catch (...) {
        cleanup();
        throw;
    }
}
#endif

} // namespace cuda_backend
} // namespace znn
