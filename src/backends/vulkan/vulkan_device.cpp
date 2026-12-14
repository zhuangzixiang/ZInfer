// ============================================================================
// vulkan_device.cpp — Vulkan 设备与内存基础设施
//
// 链路: vulkan-1.dll 动态加载(驱动自带) → 独立计算队列 → 主机可见内存
// (v1 简化: HOST_VISIBLE|HOST_COHERENT, 免 staging; 独占内存优化属后续)。
// 管线: SPIR-V 构建期嵌入, 运行时按(着色器, 特化常量)缓存。
// ============================================================================
#include "backends/vulkan/vulkan_backend.hpp"

#if defined(ZNN_VULKAN)

#include "vulkan/vulkan.h"
#include <cstring>
#include <cstdio>
#include <atomic>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <string>
#ifdef _WIN32
  #include <windows.h>
#endif

namespace znn {
namespace vulkan_backend {

// 管线与缓存类型(device 命名空间 —— 桥与内核共享, 不匿名)
namespace device {
struct Pipeline {
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkDescriptorSetLayout dsl;
    VkDescriptorSet ds;
};
struct PipeKey {
    const uint32_t* code;
    size_t bytes;
    uint32_t c0, c1, c2;
    uint32_t nbind;      // 存储缓冲绑定数(2..8; 0 视为 3, 兼容旧调用)
    bool operator==(const PipeKey& o) const {
        return code == o.code && bytes == o.bytes && c0 == o.c0 && c1 == o.c1
               && c2 == o.c2 && nbind == o.nbind;
    }
};
struct PipeKeyHash {
    size_t operator()(const PipeKey& k) const {
        return std::hash<const void*>()(k.code) ^ (k.c0 * 31) ^ (k.c1 << 8)
               ^ (k.c2 << 4) ^ (k.nbind << 16);
    }
};
} // namespace device

namespace {

// ---- 动态加载(与 dynlib 同哲学: 缺驱动则全回落) ----
#ifdef _WIN32
  #define VK_DL(name)   reinterpret_cast<void*>(GetProcAddress(hmod_, name))
  HMODULE hmod_ = nullptr;
  void* vk_open_lib() {
    if (!hmod_) hmod_ = LoadLibraryA("vulkan-1.dll");
    return hmod_ ? (void*)1 : nullptr;
  }
#else
  #include <dlfcn.h>
  void* vk_lib_ = nullptr;
  void* vk_open_lib() {
    if (!vk_lib_) vk_lib_ = dlopen("libvulkan.so.1", RTLD_LAZY);
    if (!vk_lib_) vk_lib_ = dlopen("libvulkan.so", RTLD_LAZY);
    return vk_lib_;
  }
  #define VK_DL(name)   dlsym(vk_lib_, name)
#endif

// 实例级函数(经 vkGetInstanceProcAddr 按实例解析)
#define VK_FOREACH_INSTANCE_FN(F)                                          \
    F(vkCreateInstance) F(vkEnumeratePhysicalDevices) F(vkGetPhysicalDeviceProperties) \
    F(vkGetPhysicalDeviceMemoryProperties) F(vkGetPhysicalDeviceQueueFamilyProperties) \
    F(vkCreateDevice) F(vkDestroyDevice) F(vkDestroyInstance) F(vkGetDeviceProcAddr) \
    F(vkEnumerateDeviceExtensionProperties)
// 设备级函数(经 vkGetDeviceProcAddr 解析)
#define VK_FOREACH_DEVICE_FN(F)                                            \
    F(vkAllocateMemory) F(vkFreeMemory) F(vkMapMemory) F(vkUnmapMemory)    \
    F(vkCreateBuffer) F(vkDestroyBuffer) F(vkBindBufferMemory)             \
    F(vkGetBufferMemoryRequirements)                                       \
    F(vkCreateShaderModule) F(vkDestroyShaderModule)                       \
    F(vkCreatePipelineLayout) F(vkDestroyPipelineLayout)                   \
    F(vkCreateComputePipelines) F(vkDestroyPipeline)                       \
    F(vkCreatePipelineCache) F(vkGetPipelineCacheData) F(vkDestroyPipelineCache) \
    F(vkCreateCommandPool) F(vkDestroyCommandPool)                         \
    F(vkAllocateCommandBuffers) F(vkFreeCommandBuffers)                    \
    F(vkBeginCommandBuffer) F(vkEndCommandBuffer) F(vkResetCommandBuffer)  \
    F(vkCmdBindPipeline) F(vkCmdBindDescriptorSets) F(vkCmdPushConstants)  \
    F(vkCmdDispatch) F(vkCmdCopyBuffer) F(vkCmdFillBuffer)                 \
    F(vkQueueSubmit) F(vkQueueWaitIdle) F(vkGetDeviceQueue)                                    \
    F(vkCreateDescriptorSetLayout) F(vkDestroyDescriptorSetLayout)         \
    F(vkCreateDescriptorPool) F(vkDestroyDescriptorPool)                   \
    F(vkAllocateDescriptorSets) F(vkUpdateDescriptorSets) F(vkFreeDescriptorSets) F(vkCmdPipelineBarrier)

#define VK_DECLARE_FN(name) PFN_##name name;
VK_FOREACH_INSTANCE_FN(VK_DECLARE_FN)
VK_FOREACH_DEVICE_FN(VK_DECLARE_FN)
#undef VK_DECLARE_FN

// ---- 全局 Vulkan 状态(进程级单次初始化; static 必要性: Vulkan 句柄
// 天然进程级, 与 cuBLAS handle 同生命周期语义) ----
struct VkState {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pdev = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfamily = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    uint32_t host_mem_idx = UINT32_MAX;    // 系统内存(小分配: CPU 写缓存 + L2 吸收)
    uint32_t local_mem_idx = UINT32_MAX;  // BAR 显存(大分配: GPU 直读 VRAM)
    uint32_t read_mem_idx = UINT32_MAX;   // CPU cached coherent readback
    uint32_t shared_bytes = 0;            // 每工作组共享内存上限(分块内核按此裁剪)
    bool ok = false;
    std::mutex mu;                       // 提交串行化(v1 单队列)
    // 缓冲池: 尺寸桶(2^n)空闲链表 —— 每调用 vkCreateBuffer+AllocateMemory
    // 是毫秒级开销, 复用免分配(与 CUDA 驱动池同动机; 归还而非销毁)
    std::unordered_map<uint64_t, std::vector<void*>> buf_pool;   // key=(类型<<48|桶)
    // 管线磁盘缓存: 首帧编译(数百 ms)一次性成本缓存到 <temp>/znn-vk-<vendor>-<device>.cache
    VkPipelineCache pcache = VK_NULL_HANDLE;
    std::string pcache_path;
};
VkState* st() {
    static VkState s;
    return &s;
}

// ---- 首帧归因(诊断专用) ----
// ZNN_VK_PROFILE=1 时对每次缓冲创建/映射与管线创建计时, 退出打印汇总;
// 关闭时不取时钟、不分配(默认零开销)。
namespace {
struct VkProfile {
    bool on = false;
    uint64_t create_n = 0, create_ns = 0;
    uint64_t alloc_n = 0, alloc_ns = 0;
    uint64_t bind_n = 0, bind_ns = 0;
    uint64_t map_n = 0, map_ns = 0;
    uint64_t big_n = 0, big_map_ns = 0;      // >16MB 的映射单独统计
    uint64_t pipe_n = 0, pipe_ns = 0;
    uint64_t slab_n = 0, slab_ns = 0;        // slab 大块分配+映射
};
VkProfile g_prof;

inline uint64_t vk_now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void dump_vk_profile() {
    const double ms = 1e-6;
    std::fprintf(stderr,
                 "[vk-prof] create=%llu/%.1fms alloc=%llu/%.1fms bind=%llu/%.1fms "
                 "map=%llu/%.1fms (big %llu/%.1fms) pipeline=%llu/%.1fms\n",
                 (unsigned long long)g_prof.create_n, g_prof.create_ns * ms,
                 (unsigned long long)g_prof.alloc_n, g_prof.alloc_ns * ms,
                 (unsigned long long)g_prof.bind_n, g_prof.bind_ns * ms,
                 (unsigned long long)g_prof.map_n, g_prof.map_ns * ms,
                 (unsigned long long)g_prof.big_n, g_prof.big_map_ns * ms,
                 (unsigned long long)g_prof.pipe_n, g_prof.pipe_ns * ms);
    std::fprintf(stderr, "[vk-prof] slab=%llu/%.1fms\n",
                 (unsigned long long)g_prof.slab_n, g_prof.slab_ns * ms);
}

void vkprof_init() {
    static bool done = false;
    if (done) return;
    done = true;
    g_prof.on = std::getenv("ZNN_VK_PROFILE") != nullptr;
    if (g_prof.on) std::atexit(dump_vk_profile);
}
} // namespace

// ---- 管线磁盘缓存 ----
// 首帧要为每个着色器/特化组合编译管线(实测数百 ms)。VkPipelineCache 允许把编译
// 结果落盘, 下次进程直接复用。路径: ZNN_VK_CACHE=<file> 指定; ZNN_VK_CACHE=0 关闭;
// 缺省放系统 temp 下按 vendor/device 命名, 跨进程稳定且不污染工作目录。
static void save_pipeline_cache() {
    VkState* v = st();
    if (v->pcache == VK_NULL_HANDLE || v->pcache_path.empty() || !vkGetPipelineCacheData) return;
    size_t n = 0;
    if (vkGetPipelineCacheData(v->dev, v->pcache, &n, nullptr) != VK_SUCCESS || n == 0) return;
    std::vector<char> buf(n);
    if (vkGetPipelineCacheData(v->dev, v->pcache, &n, buf.data()) != VK_SUCCESS || n == 0) return;
    const std::string tmp = v->pcache_path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f.write(buf.data(), std::streamsize(n));
        if (!f) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, v->pcache_path, ec);
    if (ec) std::filesystem::remove(tmp, ec);
    if (g_prof.on) std::fprintf(stderr, "[vk-prof] cache saved=%zu bytes\n", n);
}

static void init_pipeline_cache() {
    VkState* v = st();
    const char* env = std::getenv("ZNN_VK_CACHE");
    if (env && env[0] == '0' && env[1] == '\0') return;   // 显式关闭
    std::string path;
    if (env && *env) {
        path = env;
    } else {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(v->pdev, &props);
        char name[128];
        std::snprintf(name, sizeof(name), "znn-vk-%04x-%04x.cache",
                      props.vendorID, props.deviceID);
        std::error_code ec;
        path = (std::filesystem::temp_directory_path(ec) / name).string();
        if (ec) return;
    }
    std::vector<char> initial;
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (f) {
            const auto size = f.tellg();
            if (size > 0 && size <= (64 << 20)) {
                initial.resize(size_t(size));
                f.seekg(0);
                f.read(initial.data(), std::streamsize(initial.size()));
                if (!f) initial.clear();
            }
        }
    }
    VkPipelineCacheCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    ci.initialDataSize = initial.size();
    ci.pInitialData = initial.empty() ? nullptr : initial.data();
    VkResult r = vkCreatePipelineCache(v->dev, &ci, nullptr, &v->pcache);
    if (r != VK_SUCCESS) {   // 缓存数据不兼容(驱动升级/换卡): 丢弃重建
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        if (vkCreatePipelineCache(v->dev, &ci, nullptr, &v->pcache) != VK_SUCCESS) {
            v->pcache = VK_NULL_HANDLE;
            return;
        }
    }
    if (g_prof.on) {   // 缓存是否真的被接受/命中(诊断)
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(v->pdev, &props);
        bool uuid_match = false;
        uint32_t hs = 0, ver = 0, vend = 0, dev = 0;
        if (initial.size() >= 32) {
            std::memcpy(&hs, initial.data(), 4);
            std::memcpy(&ver, initial.data() + 4, 4);
            std::memcpy(&vend, initial.data() + 24, 4);
            std::memcpy(&dev, initial.data() + 28, 4);
            uuid_match = std::memcmp(initial.data() + 8, props.pipelineCacheUUID, 16) == 0;
        }
        std::fprintf(stderr,
                     "[vk-prof] cache path=%s loaded=%zu create_st=%d header(hs=%u ver=%u vendor=%04x device=%04x) "
                     "gpu(vendor=%04x device=%04x) uuid_match=%d\n",
                     path.c_str(), initial.size(), (int)r, hs, ver, vend, dev,
                     props.vendorID, props.deviceID, int(uuid_match));
    }
    v->pcache_path = path;
    std::atexit(save_pipeline_cache);
}

bool init_vulkan() {
    VkState* v = st();
    vkprof_init();
    if (v->ok || !vk_open_lib()) return v->ok;
    auto gipa = (PFN_vkGetInstanceProcAddr)VK_DL("vkGetInstanceProcAddr");
    if (!gipa) { std::fprintf(stderr, "[vk] no gipa\n"); return false; }
    // 全局级仅 vkCreateInstance 可直取; 其余在实例创建后经 gipa(inst) 解析
    vkCreateInstance = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!vkCreateInstance) {
        std::fprintf(stderr, "[vk] no createInstance entry\n");
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;   // 计算所需最低版(推送常量+storage)
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    // 校验层(若装了 SDK): 每次非法 API 用法直接打印 —— GPU 问题的权威诊断
    if (std::getenv("ZNN_VK_VALIDATE")) {
        auto enumLayers = (PFN_vkEnumerateInstanceLayerProperties)
            gipa(VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties");
        if (enumLayers) {
            uint32_t nl = 0;
            enumLayers(&nl, nullptr);
            std::vector<VkLayerProperties> props(nl);
            enumLayers(&nl, props.data());
            for (const auto& p : props) {
                if (std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                    static const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
                    ci.enabledLayerCount = 1;
                    ci.ppEnabledLayerNames = layers;
                    std::fprintf(stderr, "[vk] validation layer ON\n");
                    break;
                }
            }
        }
    }
    const VkResult rci = vkCreateInstance(&ci, nullptr, &v->inst);
    if (rci != VK_SUCCESS) return false;
#define VK_LOAD_I2(name)                                                   \
    name = (PFN_##name)gipa(v->inst, #name);                               \
    /* Android loader 对经实例句柄查询的全局级命令(vkCreateInstance 等)返回 NULL */ \
    if (!name) name = (PFN_##name)VK_DL(#name);                            \
    if (!name) { std::fprintf(stderr, "[vk] inst-fn %s null\n", #name); return false; }
    VK_FOREACH_INSTANCE_FN(VK_LOAD_I2)
#undef VK_LOAD_I2

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(v->inst, &ndev, nullptr);
    if (ndev == 0) return false;
    std::vector<VkPhysicalDevice> devs(ndev);
    vkEnumeratePhysicalDevices(v->inst, &ndev, devs.data());
    v->pdev = devs[0];

    // 计算队列族
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->pdev, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(v->pdev, &nq, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            v->qfamily = i;
            found = true;
            break;
        }
    }
    if (!found) { std::fprintf(stderr, "[vk] no compute queue\n"); return false; }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = v->qfamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    const VkResult rdv = vkCreateDevice(v->pdev, &dci, nullptr, &v->dev);
    if (rdv != VK_SUCCESS) return false;
#define VK_LOAD_DEV(name)                                                  \
    name = (PFN_##name)vkGetDeviceProcAddr(v->dev, #name);                 \
    if (!name) { std::fprintf(stderr, "[vk] dev-fn %s null\n", #name); return false; }
    VK_FOREACH_DEVICE_FN(VK_LOAD_DEV)
#undef VK_LOAD_DEV
    vkGetDeviceQueue(v->dev, v->qfamily, 0, &v->queue);
    init_pipeline_cache();
    // 内存类型选择: 优先 DEVICE_LOCAL+HOST_VISIBLE(BAR 显存, 680GB/s);
    // 兜底首个 HOST_VISIBLE。此前取首个可见类型(常为系统内存堆) ——
    // GPU 经 PCIe 读取(~25GB/s), 大矩阵 L2 失效后崩塌(存量缺口, 本块修复)
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(v->pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
        if ((f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) continue;
        if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) v->read_mem_idx = i;
        if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            v->local_mem_idx = i;         // BAR 显存(大矩阵: GPU 直读 VRAM)
        } else if (v->host_mem_idx == UINT32_MAX) {
            v->host_mem_idx = i;          // 系统内存(小矩阵实测更快)
        }
    }
    if (v->host_mem_idx == UINT32_MAX) v->host_mem_idx = v->local_mem_idx;
    if (v->host_mem_idx == UINT32_MAX) return false;
    if (v->read_mem_idx == UINT32_MAX) v->read_mem_idx = v->host_mem_idx;
    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(v->pdev, &dev_props);
    v->shared_bytes = dev_props.limits.maxComputeSharedMemorySize;

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = v->qfamily;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(v->dev, &pci, nullptr, &v->pool) != VK_SUCCESS) return false;

    VkDescriptorPoolSize dpsz[1] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384 * 8}};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 16384;
    dpi.poolSizeCount = 1;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.pPoolSizes = dpsz;
    if (vkCreateDescriptorPool(v->dev, &dpi, nullptr, &v->dpool) != VK_SUCCESS) {
        return false;
    }
    v->ok = true;
    return true;
}

// ---- 内存分配: Buffer + DeviceMemory 绑定, 句柄内携带两者 ----
// 可选子分配(ZNN_VK_SLAB_MB>0, 默认关闭): 首帧每个缓冲一次 vkAllocateMemory
// 实测 ~0.3ms/次(unifp@640 首帧 675 次 ≈ 200ms), 改为按内存类型切大块(slab)再
// vkBindBufferMemory(offset) 细分。映射整块一次, 子缓冲指针 = 基址 + 偏移。
struct VkSlab {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    size_t cap = 0;
    size_t used = 0;
    uint32_t mem_idx = 0;
};
struct VkBuf {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;          // 主机可见: 常驻映射
    size_t cap;
    uint32_t mem_idx;
    VkSlab* slab = nullptr;   // 非空 = 内存来自 slab, free 时不释放 mem
    size_t offset = 0;
};

size_t slab_total_bytes() {
    static const size_t v = [] {
        const char* e = std::getenv("ZNN_VK_SLAB_MB");
        long mb = e ? std::strtol(e, nullptr, 10) : 0;
        if (mb < 0) mb = 0;
        if (mb > 2048) mb = 2048;
        return size_t(mb) << 20;
    }();
    return v;
}

// 从 (mem_idx) 的 slab 列表里切一块对齐区间; 不够则新开一块。
VkSlab* slab_acquire(uint32_t mem_idx, size_t align, size_t need, size_t* out_off) {
    const size_t cap = slab_total_bytes();
    if (cap == 0 || need > cap || align == 0) return nullptr;
    VkState* v = st();
    static std::mutex slab_mu;
    static std::vector<VkSlab*> slabs;
    std::lock_guard<std::mutex> lk(slab_mu);
    for (VkSlab* s : slabs) {
        if (s->mem_idx != mem_idx) continue;
        const size_t off = ((s->used + align - 1) / align) * align;
        if (off + need <= s->cap) {
            s->used = off + need;
            *out_off = off;
            return s;
        }
    }
    const uint64_t tslab = g_prof.on ? vk_now_ns() : 0;
    VkSlab* s = new VkSlab();
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = cap;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(v->dev, &mai, nullptr, &s->mem) != VK_SUCCESS) {
        delete s;
        return nullptr;
    }
    void* mapped = nullptr;
    if (vkMapMemory(v->dev, s->mem, 0, cap, 0, &mapped) != VK_SUCCESS) {
        vkFreeMemory(v->dev, s->mem, nullptr);
        delete s;
        return nullptr;
    }
    s->mapped = mapped;
    s->cap = cap;
    s->mem_idx = mem_idx;
    slabs.push_back(s);
    *out_off = 0;
    s->used = need;
    if (g_prof.on) { ++g_prof.slab_n; g_prof.slab_ns += vk_now_ns() - tslab; }
    return s;
}

} // namespace

bool available() {
    static const bool ok = init_vulkan();
    return ok;
}

namespace {
size_t bucket_of(size_t bytes) {          // 桶 = ≥256 的下一个 2^n
    size_t b = 256;
    while (b < bytes) b <<= 1;
    return b;
}
}

static void* alloc_type(size_t bytes, uint32_t mem_idx) {
    VkState* v = st();
    if (!v->ok || bytes == 0) return nullptr;
    const bool prof = g_prof.on;
    uint64_t tprof = prof ? vk_now_ns() : 0;
    // Pools are separated by memory type, so readback and compute never mix.
    {   // 池命中(key = 类型<<48|桶; 超大块不池化)
        if (bytes <= (size_t)256 << 20) {
        const uint64_t key = ((uint64_t)mem_idx << 48) | bucket_of(bytes);
        std::lock_guard<std::mutex> lk(v->mu);
        auto it = v->buf_pool.find(key);
        if (it != v->buf_pool.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            return p;
        }
        bytes = key & 0xFFFFFFFFFFFFULL;  // 新建按桶容量(下次可复用)
        }
    }
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
              | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    if (vkCreateBuffer(v->dev, &bci, nullptr, &buf) != VK_SUCCESS) return nullptr;
    if (prof) { ++g_prof.create_n; g_prof.create_ns += vk_now_ns() - tprof; tprof = vk_now_ns(); }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, buf, &mr);
    // 内存类型须同时满足: 主机可见 且 缓冲区需求位掩码
    if (((mr.memoryTypeBits >> mem_idx) & 1) == 0) {   // 类型与缓冲不兼容
        std::fprintf(stderr, "[vk] alloc: no compatible host memory\n");
        vkDestroyBuffer(v->dev, buf, nullptr);
        return nullptr;
    }
    // 可选: 从 slab 切一块(仅当该内存类型与缓冲需求兼容)
    if (slab_total_bytes() > 0) {
        size_t off = 0;
        // 子缓冲偏移至少 16B 对齐: 缓冲基址一律支持 vec4 访问(独立分配绑在
        // 偏移 0, 天然满足); 着色器按行距 4 的倍数即整行 vec4 读写
        const size_t align = mr.alignment && mr.alignment > 16 ? size_t(mr.alignment) : size_t(16);
        if (VkSlab* s = slab_acquire(mem_idx, align, size_t(mr.size), &off)) {
            if (vkBindBufferMemory(v->dev, buf, s->mem, off) != VK_SUCCESS) {
                vkDestroyBuffer(v->dev, buf, nullptr);
                return nullptr;
            }
            return new VkBuf{buf, VK_NULL_HANDLE, static_cast<char*>(s->mapped) + off,
                             bytes, mem_idx, s, off};
        }
    }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_idx;
    VkDeviceMemory mem;
    const VkResult ram = vkAllocateMemory(v->dev, &mai, nullptr, &mem);
    if (prof) { ++g_prof.alloc_n; g_prof.alloc_ns += vk_now_ns() - tprof; tprof = vk_now_ns(); }
    if (ram != VK_SUCCESS) {
        std::fprintf(stderr, "[vk] alloc memory st=%d\n", (int)ram);
        vkDestroyBuffer(v->dev, buf, nullptr);
        return nullptr;
    }
    const VkResult rbm = vkBindBufferMemory(v->dev, buf, mem, 0);
    if (prof) { ++g_prof.bind_n; g_prof.bind_ns += vk_now_ns() - tprof; tprof = vk_now_ns(); }
    if (rbm != VK_SUCCESS) {
        std::fprintf(stderr, "[vk] bind st=%d\n", (int)rbm);
        vkFreeMemory(v->dev, mem, nullptr);
        vkDestroyBuffer(v->dev, buf, nullptr);
        return nullptr;
    }
    void* mapped = nullptr;
    const VkResult rmp = vkMapMemory(v->dev, mem, 0, bytes, 0, &mapped);
    if (prof) {
        const uint64_t d = vk_now_ns() - tprof;
        ++g_prof.map_n; g_prof.map_ns += d;
        if (bytes > (size_t(16) << 20)) { ++g_prof.big_n; g_prof.big_map_ns += d; }
    }
    if (rmp != VK_SUCCESS) {
        std::fprintf(stderr, "[vk] map st=%d\n", (int)rmp);
        vkFreeMemory(v->dev, mem, nullptr);
        vkDestroyBuffer(v->dev, buf, nullptr);
        return nullptr;
    }
    return new VkBuf{buf, mem, mapped, bytes, mem_idx};
}

void* alloc(size_t bytes) {
    VkState* v = st();
    // Local computation is the automatic default; 0 is a diagnostic override.
    const char* setting = std::getenv("ZNN_VK_LOCAL");
    const bool local = !setting || std::strcmp(setting, "0") != 0;
    if (local && v->local_mem_idx != UINT32_MAX) {
        if (void* p = alloc_type(bytes, v->local_mem_idx)) return p;
    }
    return alloc_type(bytes, v->host_mem_idx);
}

void return_to_pool(void* p);               // 前置声明(定义在后; 池归还)
void release(void* p);                      // 前置声明(定义在后; 已无命令引用后的释放)

// ---- 延迟提交(批量派发): 算子只录制不等待, 真正的主机-设备边界才同步 ----
// 动机: 此前每算子 begin+submit+waitIdle(~0.6-1ms 固定成本), 300 算子级
// 模型在 VK 上被同步开销饿死(UniFP 实测 413ms vs CUDA 16.8ms)。
// ZNN_VK_EAGER=1 恢复逐算子同步(对拍/调试)。
//
// 分段提交: 命令按"段"录制, 当前段录够就先提交, 主机接着录下一段 —— GPU 执行与
// 主机录制并行(整帧录完才提交时两者串行: yolo@128 实测主机 0.87ms + GPU 1.00ms)。
// 段长: 一帧的首段取 ZNN_VK_SEG_US 微秒(让 GPU 尽早开工), 之后每段翻倍到上限
// 为止 —— 每个提交边界 GPU 侧实测约 11us 固定开销, 段切太碎不划算; 但段长超过
// GPU 手里的积压时 GPU 会空等主机, 所以上限不宜过大(yolo@128 实测: 上限 100us
// 1.28ms, 400us 1.53ms)。每段自带命令缓冲/描述符集/待释放缓冲。提交不带栅栏:
// 段是否做完只按队列整体确认(同一队列按序执行, 空闲即全部做完) —— 帧末 flush
// 与提交环绕回时各等一次。每个命令后都有存储屏障, 跨段依赖无需额外同步。
// ZNN_VK_SEG_US=<首段长>[,<段长上限>](微秒; 只给首段长 = 段长固定);
// =0 即帧末一次提交(同二进制对照用)。
namespace {
constexpr int kSegments = 64;               // 提交环长度: 主机最多领先 GPU 这么多段
struct Segment {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds;        // 本段录过的描述符集(执行完才可释放)
    std::vector<void*> freed;               // 本段可能仍引用的已释放缓冲(执行完才回收)
    uint64_t seq = 0;                       // 提交序号(取"最新的一段"用)
    std::chrono::steady_clock::time_point opened{};
    bool pending = false;                   // 已提交、尚未确认执行完
};
Segment g_seg[kSegments];
int g_open = 0;                             // 正在录制(或下一个要录)的段
int g_inflight = 0;                         // 已提交、尚未确认执行完的段数
uint64_t g_seq = 0;
bool g_dirty = false;                       // 当前段有未提交命令
bool g_eager = false;                       // ZNN_VK_EAGER 模式
int64_t g_seg_us = 25;                      // 一帧首段的段长(微秒)
int64_t g_seg_cap_us = 100;                 // 段长上限(微秒)
int64_t g_seg_limit = 25;                   // 当前段的段长上限(微秒)
bool g_defer_ready = false;

void defer_init() {
    if (!g_defer_ready) {
        g_defer_ready = true;
        g_eager = std::getenv("ZNN_VK_EAGER") != nullptr;
        if (const char* us = std::getenv("ZNN_VK_SEG_US")) {
            char* end = nullptr;
            const long first = std::strtol(us, &end, 10);
            if (first >= 0) {
                g_seg_us = first;
                g_seg_cap_us = first;       // 未指定上限: 段长固定
            }
            if (end && *end == ',') {
                const long cap = std::strtol(end + 1, nullptr, 10);
                if (cap > 0) g_seg_cap_us = cap;
            }
        }
    }
}

void wait_all() {                           // 等队列里全部段执行完
    if (g_inflight == 0) return;
    vkQueueWaitIdle(st()->queue);           // 队列按序执行: 空闲即全部段做完
    for (Segment& s : g_seg) s.pending = false;
    g_inflight = 0;
}

void drain(Segment& s) {                    // 段执行完之后: 回收它持有的描述符集与缓冲
    if (!s.ds.empty()) {
        VkState* v = st();
        vkFreeDescriptorSets(v->dev, v->dpool, (uint32_t)s.ds.size(), s.ds.data());
        s.ds.clear();
    }
    for (void* p : s.freed) release(p);
    s.freed.clear();
}

void submit_open() {                        // 提交正在录制的那段(不等待)
    VkState* v = st();
    if (!g_dirty) return;
    Segment& s = g_seg[g_open];
    vkEndCommandBuffer(s.cb);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &s.cb;
    const VkResult rs = vkQueueSubmit(v->queue, 1, &si, VK_NULL_HANDLE);
    if (rs != VK_SUCCESS) {                 // [诊断] 设备丢失/提交失败
        std::fprintf(stderr, "[vk] submit st=%d\n", (int)rs);
    }
    s.pending = true;
    s.seq = ++g_seq;
    ++g_inflight;
    g_dirty = false;
    g_open = (g_open + 1) % kSegments;
}
} // namespace

// 同 cb 内相邻内核的存储缓冲写->读依赖(Vulkan 无隐式内存一致性;
// 旧逐算子 waitIdle 掩盖了此需求, 延迟提交后必须显式屏障)
static void storage_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT
                     | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                     | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                              | VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                              | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void flush() {                              // 主机-设备同步屏障: 提交当前段, 等队列执行完
    defer_init();
    struct Timing {
        std::ofstream log;uint64_t sequence=0;
        Timing(){if(const char* p=std::getenv("ZNN_VK_TIMING_FILE")){log.open(p);log<<"flush,descriptors,submit_ms,wait_ms,cleanup_ms,segments\n";}}
    };
    static Timing timing;
    const bool timed=timing.log.is_open();
    using Clock=std::chrono::steady_clock;
    auto stamp=[&](){return timed?Clock::now():Clock::time_point{};};
    // 本帧(自上次 flush 起)的派发数与已提前提交的段数
    size_t descriptors = 0;
    for (const Segment& s : g_seg) descriptors += s.ds.size();
    const int early = g_inflight;
    if (!g_dirty && early == 0) return;
    auto t0=stamp();
    submit_open();
    auto t1=stamp();
    wait_all();
    auto t2=stamp();
    for (Segment& s : g_seg) drain(s);
    g_open = 0;                             // 整帧同步后回到第一格: 逐帧同步的负载复用同几个缓冲
    if(timed){auto t3=stamp();auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
        timing.log<<++timing.sequence<<','<<descriptors<<','<<ms(t0,t1)<<','<<ms(t1,t2)<<','<<ms(t2,t3)<<','<<early<<'\n';}
}

void return_to_pool(void* p) {             // 队列空闲前提下的池归还
    VkState* v = st();
    VkBuf* b = static_cast<VkBuf*>(p);
    std::lock_guard<std::mutex> lk(v->mu);
    auto& bucket =
        v->buf_pool[((uint64_t)b->mem_idx << 48) | bucket_of(b->cap)];
    for (void* q : bucket) {   // [diag] 双重入池 = 双重释放
        if (q == p) {
            std::fprintf(stderr, "[vk] POOL DOUBLE-FREE %p!\n", p);
            break;
        }
    }
    bucket.push_back(p);
}

void release(void* p) {                     // 已无未执行完的命令引用 p: 回池或销毁
    VkState* v = st();
    VkBuf* b = static_cast<VkBuf*>(p);
    if (b->cap <= (size_t)256 << 20) {      // 池内块归还复用; 超大块真销毁
        return_to_pool(p);
        return;
    }
    if (!b->slab) {
        vkUnmapMemory(v->dev, b->mem);
        vkFreeMemory(v->dev, b->mem, nullptr);
    }
    vkDestroyBuffer(v->dev, b->buf, nullptr);
    delete b;
}

void free(void* p) {
    if (!p) return;
    VkState* v = st();
    if (!v->ok) {
        delete static_cast<VkBuf*>(p);
        return;
    }
    // 有未执行完的命令可能引用 p: 挂到最新的一段(正在录制的段; 没有则最近提交的
    // 那段)。同一队列按提交顺序执行, 最新的一段做完, 引用 p 的段就都做完了。
    Segment* latest = nullptr;
    if (g_dirty) {
        latest = &g_seg[g_open];
    } else {
        for (Segment& s : g_seg)
            if (s.pending && (!latest || s.seq > latest->seq)) latest = &s;
    }
    if (latest) {
        latest->freed.push_back(p);
        return;
    }
    release(p);
}

namespace device { VkCommandBuffer begin_cmd(); }
void fill_f32(void* p,size_t count,float value) {
    if(!count)return;
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    auto cb=device::begin_cmd();
    vkCmdFillBuffer(cb,static_cast<VkBuf*>(p)->buf,0,count*sizeof(float),bits);
    storage_barrier(cb);
    if(g_eager)flush();
}
// Upload remains a coherent mapped write. Readback uses a GPU transfer to
// cached host memory: reading uncached BAR memory from the CPU is very slow.
void copy_host_to_device(void* dst, const void* src, size_t bytes) {
    flush();                                // 主机写映射内存前等待队列清空
    memcpy(static_cast<VkBuf*>(dst)->mapped, src, bytes);
}
void copy_device_to_host(void* dst, const void* src, size_t bytes) {
    copy_device_to_host_off(dst, src, 0, bytes);
}

void copy_device_to_host_off(void* dst, const void* src, size_t soff,
                             size_t bytes) {
    if (!bytes) return;
    const auto* source = static_cast<const VkBuf*>(src);
    if (soff > source->cap || bytes > source->cap - soff)
        throw std::runtime_error("Vulkan readback outside allocation");
    VkBuf* staging = nullptr;
    if (source->mem_idx != st()->read_mem_idx && bytes >= 256)
        staging = static_cast<VkBuf*>(alloc_type(bytes, st()->read_mem_idx));
    if (staging) {
        auto cb = device::begin_cmd();
        storage_barrier(cb);
        VkBufferCopy region{soff, 0, bytes};
        vkCmdCopyBuffer(cb, source->buf, staging->buf, 1, &region);
        VkMemoryBarrier host{};
        host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        flush();
        memcpy(dst, staging->mapped, bytes);
        free(staging);
    } else {
        flush();
        memcpy(dst, static_cast<const char*>(source->mapped) + soff, bytes);
    }
}

// ---- 计算派发入口(内核文件使用) ----
namespace device {

VkDevice dev() { return st()->dev; }
std::mutex& mutex() { return st()->mu; }

VkCommandBuffer begin_cmd() {
    defer_init();
    VkState* v = st();
    if (g_dirty && g_seg_us > 0) {          // 当前段录够了: 先交出去, GPU 边执行主机边录
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - g_seg[g_open].opened).count();
        if (us >= g_seg_limit) submit_open();
    }
    if (!g_dirty) {
        // 段长: 一帧的首段取短段(GPU 可能空转, 尽早开工); 之后翻倍到上限为止
        const int64_t doubled = g_seg_limit * 2;
        g_seg_limit = g_inflight == 0 ? g_seg_us : (doubled < g_seg_cap_us ? doubled : g_seg_cap_us);
        if (g_seg[g_open].pending) {        // 提交环绕回: 这一格的段还在队列里
            wait_all();
            for (Segment& s : g_seg) drain(s);
        }
        Segment& s = g_seg[g_open];
        if (s.cb == VK_NULL_HANDLE) {
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = v->pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            vkAllocateCommandBuffers(v->dev, &ai, &s.cb);
        }
        vkResetCommandBuffer(s.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(s.cb, &bi);
        g_dirty = true;
        s.opened = std::chrono::steady_clock::now();
    }
    return g_seg[g_open].cb;
}

// 兼容旧签名: eager 模式逐算子提交等待; 延迟模式仅标记(由 flush 收尾)
void submit_wait(VkCommandBuffer cb) {
    (void)cb;
    if (g_eager) flush();
}

void d2d(VkBuffer dst, VkBuffer src, size_t bytes,
         VkDeviceSize doff, VkDeviceSize soff) {
    VkCommandBuffer cb = begin_cmd();
    VkBufferCopy c{};
    c.size = bytes;
    c.dstOffset = doff;   // VkBufferCopy 偏移无对齐限制(绑定层才有)
    c.srcOffset = soff;
    vkCmdCopyBuffer(cb, src, dst, 1, &c);
    storage_barrier(cb);
    submit_wait(cb);
}

void fill0(VkBuffer buf, size_t bytes) {
    VkCommandBuffer cb = begin_cmd();
    vkCmdFillBuffer(cb, buf, 0, bytes, 0);
    storage_barrier(cb);
    submit_wait(cb);
}

void* raw_buf(void* p) { return static_cast<VkBuf*>(p); }   // VkBuf 句柄
void* mapped_of(void* p) {
    flush();                                // 映射指针直读(损失/优化器)前同步
    return static_cast<VkBuf*>(p)->mapped;
}


bool get_pipeline(PipeKey key, const size_t* push_sizes,   // [storage, push]
                  Pipeline* out) {
    VkState* v = st();
    static std::unordered_map<PipeKey, Pipeline, PipeKeyHash> cache;
    auto it = cache.find(key);
    if (it != cache.end()) {
        *out = it->second;
        return true;
    }
    // 存储缓冲绑定(通用形态: 按内核需要 2..8 个)
    const uint32_t nb = key.nbind == 0 ? 3 : key.nbind;
    VkDescriptorSetLayoutBinding lb[8];
    for (uint32_t i = 0; i < nb; ++i) {
        lb[i].binding = i;
        lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        lb[i].descriptorCount = 1;
        lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = nb;
    dli.pBindings = lb;
    VkDescriptorSetLayout dsl;
    if (vkCreateDescriptorSetLayout(v->dev, &dli, nullptr, &dsl) != VK_SUCCESS) {
        return false;
    }
    // 推送常量(规约着色器 ~96B > 默认 128 上限内; 足够)
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 128;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    if (vkCreatePipelineLayout(v->dev, &pli, nullptr, &layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(v->dev, dsl, nullptr);
        return false;
    }
    VkShaderModuleCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sci.codeSize = key.bytes;
    sci.pCode = key.code;
    VkShaderModule mod;
    static const bool vk_diag = std::getenv("ZNN_VK_DIAGNOSTICS") != nullptr;
    const VkResult rsm = vkCreateShaderModule(v->dev, &sci, nullptr, &mod);
    if (vk_diag) std::fprintf(stderr, "[pg] shader st=%d\n", (int)rsm);
    if (rsm != VK_SUCCESS) {
        vkDestroyPipelineLayout(v->dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(v->dev, dsl, nullptr);
        return false;
    }
    static VkSpecializationMapEntry me[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    static uint32_t spec_store[3];           // pData 缺失曾致驱动崩溃
    spec_store[0] = key.c0;
    spec_store[1] = key.c1;
    spec_store[2] = key.c2;
    VkSpecializationInfo spi{};
    spi.mapEntryCount = 3;
    spi.pMapEntries = me;
    spi.dataSize = 12;
    spi.pData = spec_store;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = &spi;
    cpi.layout = layout;
    VkPipeline pipe;
    const uint64_t tpipe = g_prof.on ? vk_now_ns() : 0;
    VkResult r = vkCreateComputePipelines(v->dev, v->pcache, 1, &cpi,
                                          nullptr, &pipe);
    if (g_prof.on) { ++g_prof.pipe_n; g_prof.pipe_ns += vk_now_ns() - tpipe; }
    if (vk_diag) std::fprintf(stderr, "[pg] pipeline st=%d\n", (int)r);
    vkDestroyShaderModule(v->dev, mod, nullptr);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(v->dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(v->dev, dsl, nullptr);
        return false;
    }
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = v->dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(v->dev, &dai, &ds) != VK_SUCCESS) {
        vkDestroyPipeline(v->dev, pipe, nullptr);
        vkDestroyPipelineLayout(v->dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(v->dev, dsl, nullptr);
        return false;
    }
    Pipeline p{layout, pipe, dsl, ds};
    cache[key] = p;
    *out = p;
    return true;
}

// 绑定 N 缓冲 + 推送常量 + 派发(同步等待); 偏移在绑定处折叠
bool dispatch_bufs(const Pipeline& p, const VkBuffer* bufs,
                   const uint64_t* offs, uint32_t nbuf,
                   const void* push, size_t push_size,
                   uint32_t gx, uint32_t gy, uint32_t gz) {
    VkState* v = st();
    // 延迟提交: 描述符集每派发新配(录制与执行间复用改绑是竞态);
    // 池耗尽即 flush(等各段执行完并回收其描述符集)后重试
    VkDescriptorSetAllocateInfo dsi{};
    dsi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsi.descriptorPool = v->dpool;
    dsi.descriptorSetCount = 1;
    dsi.pSetLayouts = &p.dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(v->dev, &dsi, &ds) != VK_SUCCESS) {
        flush();
        if (vkAllocateDescriptorSets(v->dev, &dsi, &ds) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk] ds alloc failed\n");
            return false;
        }
    }
    VkDescriptorBufferInfo bi[8] = {};
    VkWriteDescriptorSet w[8] = {};   // pNext 未清零曾致驱动崩溃
    for (uint32_t i = 0; i < nbuf; ++i) {
        bi[i] = VkDescriptorBufferInfo{bufs[i], offs ? offs[i] : 0,
                                       VK_WHOLE_SIZE};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(v->dev, nbuf, w, 0, nullptr);
    VkCommandBuffer cb = begin_cmd();       // 可能先把上一段交出去再开新段
    g_seg[g_open].ds.push_back(ds);         // 描述符集归录制它的段: 段执行完才可释放
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1,
                            &ds, 0, nullptr);
    if (push) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           (uint32_t)push_size, push);
    }
    vkCmdDispatch(cb, gx, gy, gz);
    storage_barrier(cb);
    submit_wait(cb);
    return true;
}

// 绑定 3 缓冲(a/b/y)的常用形态
bool dispatch(const Pipeline& p, VkBuffer a, uint64_t aoff, VkBuffer b,
              uint64_t boff, VkBuffer y, uint64_t yoff,
              const void* push, size_t push_size,
              uint32_t gx, uint32_t gy, uint32_t gz) {
    const VkBuffer bufs[3] = {a, b, y};
    const uint64_t offs[3] = {aoff, boff, yoff};
    return dispatch_bufs(p, bufs, offs, 3, push, push_size, gx, gy, gz);
}

VkBuffer buf_of(void* p) { return static_cast<VkBuf*>(p)->buf; }

} // namespace device

void copy_device_to_device(void* dst, const void* src, size_t bytes) {
    device::d2d(device::buf_of(dst), device::buf_of(const_cast<void*>(src)),
                bytes, 0, 0);
}

void copy_device_to_device_off(void* dst, uint64_t doff, const void* src,
                               uint64_t soff, size_t bytes) {
    device::d2d(device::buf_of(dst), device::buf_of(const_cast<void*>(src)),
                bytes, (VkDeviceSize)doff, (VkDeviceSize)soff);
}

void memset0(void* p, size_t bytes) {
    device::fill0(device::buf_of(p), bytes);
}

size_t shared_memory_bytes() { return st()->shared_bytes; }

// ---- 内核桥(隐藏 Vk* 类型; kernels 文件经不透明句柄使用) ----
namespace device_bridge {

void* get_pipeline(const void* code, size_t bytes, unsigned c0, unsigned c1,
                   unsigned nbind, unsigned c2) {
    static std::unordered_map<uint64_t, void*> bridge_cache;   // 指针+常量→管线
    const uint64_t key = (uint64_t)(uintptr_t)code ^ ((uint64_t)c0 << 40)
                         ^ ((uint64_t)c1 << 48) ^ ((uint64_t)nbind << 56)
                         ^ ((uint64_t)c2 << 36);
    auto it = bridge_cache.find(key);
    if (it != bridge_cache.end()) return it->second;
    device::Pipeline p;
    if (!device::get_pipeline({(const uint32_t*)code, bytes, c0, c1, c2, nbind},
                              nullptr, &p)) {
        return nullptr;
    }
    // Pipeline 是缓存值拷贝(句柄型字段), 堆上驻留一份供桥使用
    void* held = new device::Pipeline(p);
    bridge_cache[key] = held;
    return held;
}

bool dispatch(void* pipe, VBuf a, VBuf b, VBuf y,
              const void* push, size_t push_size,
              unsigned gx, unsigned gy, unsigned gz) {
    device::Pipeline* p = static_cast<device::Pipeline*>(pipe);
    return device::dispatch(*p, device::buf_of(a.h), a.off,
                            device::buf_of(b.h), b.off,
                            device::buf_of(y.h), y.off,
                            push, push_size, gx, gy, gz);
}

bool dispatch_bufs(void* pipe, const VBuf* bufs, int nbuf,
                   const void* push, size_t push_size,
                   unsigned gx, unsigned gy, unsigned gz) {
    device::Pipeline* p = static_cast<device::Pipeline*>(pipe);
    VkBuffer bs[8];
    uint64_t offs[8];
    for (int i = 0; i < nbuf; ++i) {
        bs[i] = device::buf_of(bufs[i].h);
        offs[i] = bufs[i].off;
    }
    return device::dispatch_bufs(*p, bs, offs, (uint32_t)nbuf, push, push_size,
                                 gx, gy, gz);
}

} // namespace device_bridge

} // namespace vulkan_backend
} // namespace znn

#endif // ZNN_VULKAN
