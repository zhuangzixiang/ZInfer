#include "cpu_memory.hpp"
#include "znn.hpp"
#include <algorithm>
#include <mutex>
#include <new>
#include <vector>

namespace znn {
namespace {
constexpr size_t alignment = 64;
size_t rounded(size_t bytes) {
    if(bytes > size_t(-1)-alignment) throw std::bad_alloc();
    return (bytes+alignment-1)&~(alignment-1);
}
struct Pool {
    struct Block { void* ptr; size_t bytes; };
    std::mutex mutex;
    std::vector<Block> free;
    CpuMemoryStats stats{};
    Pool() { stats.budget_bytes=size_t(256)*1024*1024; free.reserve(2048); }
    ~Pool() { for(auto b:free) ::operator delete(b.ptr,std::align_val_t(alignment)); }
    void trim(size_t target) {
        while(!free.empty() && stats.cached_bytes>target) {
            auto b=free.back(); free.pop_back(); stats.cached_bytes-=b.bytes;
            ::operator delete(b.ptr,std::align_val_t(alignment));
        }
    }
};
Pool& pool() { static Pool p; return p; }
}
void* cpu_acquire(size_t bytes) {
    if(!bytes)return nullptr;
    bytes=rounded(bytes);
    auto& p=pool(); std::lock_guard<std::mutex> lock(p.mutex);
    void* ptr=nullptr;
    for(size_t i=0;i<p.free.size();++i)if(p.free[i].bytes==bytes) {
        ptr=p.free[i].ptr;p.free[i]=p.free.back();p.free.pop_back();
        p.stats.cached_bytes-=bytes;++p.stats.reuse_count;break;
    }
    if(!ptr){ptr=::operator new(bytes,std::align_val_t(alignment));++p.stats.allocation_count;}
    p.stats.live_bytes+=bytes;
    p.stats.peak_live_bytes=std::max(p.stats.peak_live_bytes,p.stats.live_bytes);
    return ptr;
}
void cpu_release(void* ptr,size_t bytes) noexcept {
    if(!ptr)return;
    bytes=rounded(bytes);
    auto& p=pool();std::lock_guard<std::mutex> lock(p.mutex);
    p.stats.live_bytes-=bytes;
    // No allocation is allowed in a destructor. reserve() fixes metadata size.
    if(bytes<=p.stats.budget_bytes && p.free.size()<p.free.capacity()) {
        p.trim(p.stats.budget_bytes-bytes);
        p.free.push_back({ptr,bytes});p.stats.cached_bytes+=bytes;
    } else ::operator delete(ptr,std::align_val_t(alignment));
}
void Runtime::set_cpu_memory_budget(size_t bytes) {
    auto& p=pool();std::lock_guard<std::mutex> lock(p.mutex);
    p.stats.budget_bytes=bytes;p.trim(bytes);
}
void Runtime::trim_cpu_memory() {
    auto& p=pool();std::lock_guard<std::mutex> lock(p.mutex);p.trim(0);
}
CpuMemoryStats Runtime::cpu_memory_stats() {
    auto& p=pool();std::lock_guard<std::mutex> lock(p.mutex);return p.stats;
}
}
