// ============================================================================
// cuda_device.cu — CUDA 后端骨架(里程碑 2 起点)
//
// 职责: 设备内存与拷贝(经 cuda_backend 接口暴露) + 执行流/CUDA 图管理。
// 编译条件: CMake ZNN_CUDA=ON 时进入构建(未开时该目录不参与编译)。
// 扩展路径(DESIGN §5.2): 新算子 = operators/foo.cu 填 kernels[CUDA] 槽位。
// ============================================================================
#include <cuda_runtime.h>
#include <unordered_set>
#include <stdexcept>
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

// 统一执行流(非默认): 图捕获的前提, 所有内核/分配/拷贝同流保序
cudaStream_t g_stream = nullptr;
cudaGraphExec_t g_exec = nullptr;         // 单图全局槽(多会话重捕获=销毁重建)
bool g_capturing = false;
// 捕获期的分配 = 图内存节点, 生命周期随图; 显式 free 对其豁免
std::unordered_set<void*> g_graph_owned;

void ensure_stream() {
    if (!g_stream) {
        check(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking), "stream create");
    }
}

} // namespace

bool available() {
    // 一次性探测并缓存: cudaSetDevice/cudaFree/pool 属性设置均为图捕获期的
    // unsafe 调用, 分配路径反复进入会作废进行中的捕获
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
    if (g_capturing) g_graph_owned.insert(p);   // 图持有: 免显式释放
    return p;
}

void free(void* p) {
    if (!p) return;
    if (g_graph_owned.count(p)) return;         // 图内存节点, 生命周期随图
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

// ---- CUDA 图: 捕获(记录一次前向) → 实例化 → 整图一次提交重放 ----
bool graph_begin() {
    ensure_stream();
    if (g_capturing) return false;
    if (cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return false;
    }
    g_capturing = true;
    return true;
}

bool graph_end() {
    if (!g_capturing) return false;
    g_capturing = false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(g_stream, &graph) != cudaSuccess || !graph) {
        g_graph_owned.clear();          // 记录未成图: 捕获期分配从未真正发生
        return false;
    }
    if (g_exec) cudaGraphExecDestroy(g_exec);
    const bool ok = cudaGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0) == cudaSuccess
                    && g_exec != nullptr;
    cudaGraphDestroy(graph);
    if (!ok) g_graph_owned.clear();
    return ok;
}

bool graph_replay() {
    if (!g_exec || g_capturing) return false;
    return cudaGraphLaunch(g_exec, g_stream) == cudaSuccess;
}

} // namespace cuda_backend
} // namespace znn
