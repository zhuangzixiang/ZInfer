// ============================================================================
// metal_device.mm — Metal 设备与内存基础设施(Apple 平台, Objective-C++)
//
// 链路: MTLCreateSystemDefaultDevice → 命令队列 → 共享内存缓冲(MTLStorageModeShared,
// CPU/GPU 均可直接访问, 免 staging —— Apple 统一内存架构天然支持)。
// 注: 本文件仅在 APPLE 平台被 CMake 选用(ZNN_METAL=ON)。
// ============================================================================
#include "backends/metal/metal_backend.hpp"
#include "backends/metal/metal_device.hpp"

#if defined(__APPLE__) && defined(ZNN_METAL)

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <array>
#include <memory>
#include <list>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include "op_profile.hpp"

namespace znn {
namespace metal_backend {

namespace {

// 进程级设备状态(Metal 对象天然进程级; 与 cuBLAS handle 同生命周期语义)
struct MtlState {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    MPSCommandBuffer* pending = nil;
    unsigned encoded = 0;
    uint64_t completed = 0;
    size_t cached = 0, allocations = 0, reuses = 0;
    struct Cached { id<MTLBuffer> buffer; size_t bytes; uint64_t ready; };
    std::vector<Cached> pool;
    bool ok = false;
    bool graph_engine = false;   // 同帧引擎黏性: 本 pending 内已跑过 MPSGraph
};
MtlState* st() {
    static MtlState s;
    return &s;
}

bool profiling() { const char* p=std::getenv("ZNN_METAL_PROFILE"); return p && *p; }
size_t pool_budget() {
    static size_t bytes=[] { const char* p=std::getenv("ZNN_METAL_POOL_MB");
        return size_t(p ? std::min(4096, std::max(0, std::atoi(p))) : 256)*1024*1024; }();
    return bytes;
}
void flush_pending() {
    device::drain_graph_conv();
    @autoreleasepool {
    auto* v=st();
    v->graph_engine = false;   // 同帧引擎黏性随排空复位
    if(!v->pending) return;
    auto cb=v->pending;
    v->pending=nil; v->encoded=0;
    auto start=std::chrono::steady_clock::now();
    [cb commit]; [cb waitUntilCompleted];
    ++v->completed;
    if(profiling()) {
        static FILE* f=[] { FILE* f=std::fopen(std::getenv("ZNN_METAL_PROFILE"),"w");
            if(f)std::fprintf(f,"label,gpu_ms,submit_wait_ms,allocations,reuses,cached_bytes,operator_context\n"); return f; }();
        if(f) { std::fprintf(f,"%s,%.6f,%.6f,%zu,%zu,%zu,%s\n",
            cb.label ? cb.label.UTF8String : "batch",
            (cb.GPUEndTime-cb.GPUStartTime)*1000.,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),
            v->allocations,v->reuses,v->cached,znn::profiling::context().c_str()); std::fflush(f); }
    }
    if(cb.status==MTLCommandBufferStatusError)
        throw std::runtime_error(std::string("znn metal command failed: ")+cb.error.localizedDescription.UTF8String);
    } // autoreleasepool
}
MPSCommandBuffer* begin_pending() {
    device::drain_graph_conv();
    auto* v=st();
    if(!v->pending) v->pending=[[MPSCommandBuffer alloc] initWithCommandBuffer:[v->queue commandBuffer]];
    return v->pending; // retainedReferences keeps encoded buffers alive
}
void finish_encoding() {
    const char* eager=std::getenv("ZNN_METAL_EAGER");
    if(++st()->encoded>=1024 || profiling() || (eager && std::strcmp(eager,"0")!=0)) flush_pending();
}

bool init_metal() {
    MtlState* v = st();
    if (v->ok) return true;
    v->device = MTLCreateSystemDefaultDevice();
    if (!v->device) return false;
    v->queue = [v->device newCommandQueue];
    v->ok = v->queue != nil;
    return v->ok;
}

// 缓冲句柄: MTLBuffer + 派生信息
struct MtlBuf {
    id<MTLBuffer> buffer;
    void* mapped;           // 共享内存: CPU 可直接访问
    size_t cap;
};

} // namespace

bool available() {
    static const bool ok = init_metal();
    return ok;
}

void* alloc(size_t bytes) {
    @autoreleasepool {
    if (!st()->ok || bytes == 0) return nullptr;
    auto* v=st();
    auto best=v->pool.end();
    for(auto i=v->pool.begin();i!=v->pool.end();++i)
        if(i->ready<=v->completed && i->bytes>=bytes && i->bytes-bytes<=bytes/4
            && (best==v->pool.end() || i->bytes<best->bytes))best=i;
    if(best!=v->pool.end()) {
        auto item=*best;v->cached-=item.bytes;v->pool.erase(best);++v->reuses;
        return new MtlBuf{item.buffer,item.buffer.contents,item.bytes};
    }
    ++v->allocations;
    id<MTLBuffer> buf = [st()->device newBufferWithLength:bytes
                                                  options:MTLStorageModeShared];
    if (!buf) return nullptr;
    return new MtlBuf{buf, buf.contents, bytes};
    } // autoreleasepool
}

void free(void* p) {
    if (!p) return;
    auto* b=static_cast<MtlBuf*>(p);auto* v=st();
    // Never reuse a buffer until all commands that could reference it complete.
    if(b->cap<=pool_budget() && v->cached<=pool_budget()-b->cap) {
        v->pool.push_back({b->buffer,b->cap,v->completed+(v->pending ? 1 : 0)});
        v->cached+=b->cap;
    }
    delete b;
}

void copy_host_to_device(void* dst, const void* src, size_t bytes) {
    flush_pending();
    memcpy(static_cast<MtlBuf*>(dst)->mapped, src, bytes);   // 共享内存直拷
}
void copy_device_to_host(void* dst, const void* src, size_t bytes) {
    flush_pending();
    memcpy(dst, static_cast<const MtlBuf*>(src)->mapped, bytes);
}

void copy_device_to_host_off(void* dst, const void* src, size_t soff,
                             size_t bytes) {
    flush_pending();
    memcpy(dst, static_cast<const char*>(static_cast<const MtlBuf*>(src)->mapped)
               + soff, bytes);
}

void copy_device_to_device(void* dst, const void* src, size_t bytes) {
    @autoreleasepool {
    MtlState* v = st();
    id<MTLCommandBuffer> cb = begin_pending();
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    MtlBuf* d = static_cast<MtlBuf*>(dst);
    MtlBuf* s = static_cast<MtlBuf*>(const_cast<void*>(src));
    [enc copyFromBuffer:s->buffer sourceOffset:0
                 toBuffer:d->buffer destinationOffset:0 size:bytes];
    [enc endEncoding];
    finish_encoding();
    } // autoreleasepool
}

void memset0(void* p, size_t bytes) {
    @autoreleasepool {
    if(!bytes)return;
    if(bytes%4) { flush_pending(); std::memset(static_cast<MtlBuf*>(p)->mapped,0,bytes); return; }
    auto cb=begin_pending(); auto enc=[cb blitCommandEncoder];
    [enc fillBuffer:static_cast<MtlBuf*>(p)->buffer range:NSMakeRange(0,bytes) value:0];
    [enc endEncoding];finish_encoding();
    } // autoreleasepool
}
void fill_f32(void* p,size_t count,float value) {
    @autoreleasepool {
    if(!count)return;
    static id<MTLComputePipelineState> pipe=nil;
    if(!pipe)pipe=device::pipeline(R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void fill32(device float* y [[buffer(0)]], constant float& value [[buffer(1)]], constant ulong& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {if(i<n)y[i]=value;}
    )MSL","fill32");
    auto cb=begin_pending();auto enc=[cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:static_cast<MtlBuf*>(p)->buffer offset:0 atIndex:0];
    [enc setBytes:&value length:sizeof(value) atIndex:1];
    uint64_t n=count;[enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];finish_encoding();
    } // autoreleasepool
}

// ---- 计算派发入口(内核文件使用; 声明见 metal_device.hpp) ----
namespace device {

#include "metal_graph_conv.hpp"

// Cache only shape-specific kernels, never tensor buffers or mutable weights.
// New matrices wrap existing buffers and offsets; no host copy or per-op wait.
void note_graph_engine() { st()->graph_engine = true; }
bool graph_engine_active() { return st()->graph_engine; }

void mps_gemm(MBuf a,MBuf b,MBuf y,int m,int n,int k,int lda,int ldb,int ldc,bool transpose_b) {
    @autoreleasepool {
    if(m<=0 || n<=0 || k<=0)throw std::runtime_error("znn MPS GEMM: invalid dimensions");
    using Key=std::array<int,7>;
    struct Plan {Key key; MPSMatrixMultiplication* kernel; MPSMatrixDescriptor *left,*right,*output;};
    static std::list<Plan> cache;
    const Key key={m,n,k,lda,ldb,ldc,int(transpose_b)};
    auto it=std::find_if(cache.begin(),cache.end(),[&](const Plan& p){return p.key==key;});
    if(it!=cache.end())cache.splice(cache.begin(),cache,it);
    else {
        MPSMatrixMultiplication* kernel=[[MPSMatrixMultiplication alloc] initWithDevice:st()->device
            transposeLeft:NO transposeRight:transpose_b resultRows:m resultColumns:n
            interiorColumns:k alpha:1.0 beta:0.0];
        if(!kernel)throw std::runtime_error("znn MPS GEMM: kernel creation failed");
        auto descriptor=[](int rows,int cols,int stride) {
            return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                rowBytes:NSUInteger(stride)*sizeof(float) dataType:MPSDataTypeFloat32];
        };
        cache.push_front({key,kernel,descriptor(m,k,lda),
            descriptor(transpose_b?n:k,transpose_b?k:n,ldb),descriptor(m,n,ldc)});
        if(cache.size()>128)cache.pop_back();
    }
    auto matrix=[](MBuf b,int rows,int cols,int stride,MPSMatrixDescriptor* desc)->MPSMatrix* {
        if(stride<cols || b.off%sizeof(float) || !b.buf ||
           b.off+(uint64_t(rows-1)*stride+cols)*sizeof(float)>b.buf.length)
            throw std::runtime_error("znn MPS GEMM: invalid buffer extent/stride");
        MPSMatrix* value=[[MPSMatrix alloc] initWithBuffer:b.buf offset:b.off descriptor:desc];
        if(!value)throw std::runtime_error("znn MPS GEMM: matrix creation failed");
        return value;
    };
    MPSMatrix* left=matrix(a,m,k,lda,cache.front().left);
    MPSMatrix* right=matrix(b,transpose_b?n:k,transpose_b?k:n,ldb,cache.front().right);
    MPSMatrix* result=matrix(y,m,n,ldc,cache.front().output);
    auto cb=begin_pending();if(profiling())cb.label=@"mps_gemm";
    [cache.front().kernel encodeToCommandBuffer:cb leftMatrix:left rightMatrix:right resultMatrix:result];
    finish_encoding();
    }
}

bool supports_simd_matrix() {
    if(@available(macOS 11.0,iOS 14.0,*))return [st()->device supportsFamily:MTLGPUFamilyApple7];
    return false;
}
id<MTLBuffer> buf_of(void* p) { return static_cast<MtlBuf*>(p)->buffer; }
void* mapped_of(void* p) { flush_pending(); return static_cast<MtlBuf*>(p)->mapped; }

// MSL 源码 → 管线(驱动运行时编译; Metal 官方路径, 无离线工具)
id<MTLComputePipelineState> pipeline(const char* msl, const char* name) {
    @autoreleasepool {
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:msl];
    struct Library {std::string source;id<MTLLibrary> library;};
    static std::list<Library> libraries;
    auto found=std::find_if(libraries.begin(),libraries.end(),[&](const Library& v){return v.source==msl;});
    id<MTLLibrary> lib=nil;
    if(found!=libraries.end()){libraries.splice(libraries.begin(),libraries,found);lib=libraries.front().library;}
    else {
        lib=[st()->device newLibraryWithSource:src options:nil error:&err];
        if(lib){libraries.push_front({msl,lib});if(libraries.size()>64)libraries.pop_back();}
    }
    if (!lib) {
        throw std::runtime_error(std::string("znn metal: MSL compile failed: ")
                                 + err.localizedDescription.UTF8String);
    }
    id<MTLFunction> fn = [lib newFunctionWithName:
                                  [NSString stringWithUTF8String:name]];
    if (!fn) {
        throw std::runtime_error("znn metal: kernel function not found");
    }
    NSError* perr = nil;
    MTLComputePipelineDescriptor* descriptor=[[MTLComputePipelineDescriptor alloc] init];
    descriptor.computeFunction=fn;
    descriptor.label=[NSString stringWithUTF8String:name];
    id<MTLComputePipelineState> p = [st()->device newComputePipelineStateWithDescriptor:descriptor
        options:MTLPipelineOptionNone reflection:nil error:&perr];
    if (!p) {
        throw std::runtime_error(std::string("znn metal: pipeline failed: ")
                                 + perr.localizedDescription.UTF8String);
    }
    return p;
    } // autoreleasepool
}

void dispatch(id<MTLComputePipelineState> p, MBuf a, MBuf b, MBuf y,
              const void* push, size_t push_size,
              MTLSize grid, MTLSize tg,
              void (^config)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
    MtlState* v = st();
    id<MTLCommandBuffer> cb = begin_pending();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    enc.label=p.label; if(profiling()) cb.label=p.label;
    [enc setBuffer:a.buf offset:a.off atIndex:0];   // 视图偏移在绑定折叠
    [enc setBuffer:b.buf offset:b.off atIndex:1];
    [enc setBuffer:y.buf offset:y.off atIndex:2];
    if (push) {
        [enc setBytes:push length:push_size atIndex:3];   // 推送常量=缓冲3
    }
    if (config) config(enc);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    finish_encoding();
    } // autoreleasepool
}

void dispatch_bufs(id<MTLComputePipelineState> p, const MBuf* bufs,
                   int nbuf, const void* push, size_t push_size,
                   MTLSize grid, MTLSize tg) {
    @autoreleasepool {
    MtlState* v = st();
    id<MTLCommandBuffer> cb = begin_pending();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    enc.label=p.label; if(profiling()) cb.label=p.label;
    for (int i = 0; i < nbuf; ++i) {
        [enc setBuffer:bufs[i].buf offset:bufs[i].off atIndex:(NSUInteger)i];
    }
    if (push) {
        [enc setBytes:push length:push_size atIndex:8];   // 推送常量=缓冲8
    }
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    finish_encoding();
    } // autoreleasepool
}

void dispatch_bufs_tg(id<MTLComputePipelineState> p, const MBuf* bufs,
                      int nbuf, const void* push, size_t push_size,
                      MTLSize grid, MTLSize tg,
                      NSUInteger tg0_bytes, NSUInteger tg1_bytes) {
    @autoreleasepool {
    MtlState* v = st();
    id<MTLCommandBuffer> cb = begin_pending();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    enc.label=p.label; if(profiling()) cb.label=p.label;
    for (int i = 0; i < nbuf; ++i) {
        [enc setBuffer:bufs[i].buf offset:bufs[i].off atIndex:(NSUInteger)i];
    }
    if (push) {
        [enc setBytes:push length:push_size atIndex:8];
    }
    if (tg0_bytes > 0) [enc setThreadgroupMemoryLength:tg0_bytes atIndex:0];
    if (tg1_bytes > 0) [enc setThreadgroupMemoryLength:tg1_bytes atIndex:1];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    finish_encoding();
    } // autoreleasepool
}

} // namespace device

bool cvpixelbuffer_size(const void* pixel_buffer, int& width, int& height) {
    if (!pixel_buffer) return false;
    auto pb = (CVPixelBufferRef)pixel_buffer;
    const size_t w = CVPixelBufferGetWidth(pb);
    const size_t h = CVPixelBufferGetHeight(pb);
    if (w == 0 || h == 0) return false;
    width = static_cast<int>(w);
    height = static_cast<int>(h);
    return true;
}

void from_cvpixelbuffer(const void* pixel_buffer, void* dst,
                        int width, int height, int format) {
    if (!pixel_buffer || !dst) {
        throw std::runtime_error("znn metal: empty CVPixelBuffer");
    }
    if (!st()->ok) {
        throw std::runtime_error("znn metal: device unavailable");
    }
    auto pb = (CVPixelBufferRef)pixel_buffer;
    const int w = static_cast<int>(CVPixelBufferGetWidth(pb));
    const int h = static_cast<int>(CVPixelBufferGetHeight(pb));
    if (w != width || h != height) {
        throw std::runtime_error("znn metal: CVPixelBuffer size mismatch");
    }
    MTLPixelFormat source_format = MTLPixelFormatBGRA8Unorm;
    bool src_bgra = true;
    bool src_float = false;
    switch (CVPixelBufferGetPixelFormatType(pb)) {
    case kCVPixelFormatType_32BGRA:
        source_format = MTLPixelFormatBGRA8Unorm;
        src_bgra = false;
        break;
    case kCVPixelFormatType_32RGBA:
        source_format = MTLPixelFormatRGBA8Unorm;
        src_bgra = false;
        break;
    case kCVPixelFormatType_64RGBAHalf:
        source_format = MTLPixelFormatRGBA16Float;
        src_bgra = false;
        src_float = true;
        break;
    case kCVPixelFormatType_128RGBAFloat:
        source_format = MTLPixelFormatRGBA32Float;
        src_bgra = false;
        src_float = true;
        break;
    default:
        throw std::runtime_error("znn metal: unsupported CVPixelBuffer pixel format");
    }
    flush_pending();
    CVMetalTextureCacheRef cache = nullptr;
    CVMetalTextureRef cv_texture = nullptr;
    auto release_refs = [&]() {
        if (cv_texture) {
            CFRelease(cv_texture);
            cv_texture = nullptr;
        }
        if (cache) {
            CFRelease(cache);
            cache = nullptr;
        }
    };
    try {
        CVReturn status = CVMetalTextureCacheCreate(
            kCFAllocatorDefault, nullptr, st()->device, nullptr, &cache);
        if (status != kCVReturnSuccess || !cache) {
            throw std::runtime_error("znn metal: create texture cache failed");
        }
        status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pb, nullptr, source_format,
            static_cast<size_t>(width), static_cast<size_t>(height), 0, &cv_texture);
        if (status != kCVReturnSuccess || !cv_texture) {
            throw std::runtime_error("znn metal: create texture from CVPixelBuffer failed");
        }
        id<MTLTexture> source_texture = CVMetalTextureGetTexture(cv_texture);
        if (!source_texture) {
            throw std::runtime_error("znn metal: CVPixelBuffer texture unavailable");
        }
        static const char* kMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void texture_to_tensor(texture2d<float, access::read> src [[texture(0)]],
                              device uchar* dst8 [[buffer(0)]],
                              device int* dst32 [[buffer(1)]],
                              device float* dstf [[buffer(2)]],
                              constant int* params [[buffer(3)]],
                              uint2 thread_position_in_grid [[thread_position_in_grid]]) {
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    const int width = params[0];
    const int height = params[1];
    const int target = params[2];
    const int src_bgra = params[3];
    const int src_float = params[4];
    if (x >= uint(width) || y >= uint(height)) return;
    float4 q = src.read(uint2(x, y));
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
            c[i] = round(c[i] * 255.0f);
        }
    }
    const int order = target % 4;
    const int component = target / 4;
    const bool target_rgb = (order == 0 || order == 2);
    const bool target_alpha = (order >= 2);
    float o[4];
    if (target_rgb) {
        o[0] = c[0]; o[1] = c[1]; o[2] = c[2]; o[3] = c[3];
    } else {
        o[0] = c[2]; o[1] = c[1]; o[2] = c[0]; o[3] = c[3];
    }
    const int channels = target_alpha ? 4 : 3;
    const uint plane = uint(width) * uint(height);
    for (int ch = 0; ch < channels; ++ch) {
        const uint index = uint(ch) * plane + y * uint(width) + x;
        if (component == 0) {
            const float v = clamp(o[ch], 0.0f, 255.0f);
            dst8[index] = uchar(round(v));
        } else if (component == 1) {
            dst32[index] = int(round(o[ch]));
        } else {
            dstf[index] = o[ch];
        }
    }
}
)MSL";
        id<MTLComputePipelineState> pipeline = device::pipeline(kMsl, "texture_to_tensor");
        if (!pipeline) {
            throw std::runtime_error("znn metal: texture conversion pipeline unavailable");
        }
        MtlBuf* dst_handle = static_cast<MtlBuf*>(dst);
        if (!dst_handle || !dst_handle->buffer) {
            throw std::runtime_error("znn metal: destination buffer unavailable");
        }
        int params[5] = {width, height, format, src_bgra ? 1 : 0, src_float ? 1 : 0};
        id<MTLCommandBuffer> command_buffer = [st()->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:source_texture atIndex:0];
        [encoder setBuffer:dst_handle->buffer offset:0 atIndex:0];
        [encoder setBuffer:dst_handle->buffer offset:0 atIndex:1];
        [encoder setBuffer:dst_handle->buffer offset:0 atIndex:2];
        [encoder setBytes:params length:sizeof(params) atIndex:3];
        MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(width),
                                   static_cast<NSUInteger>(height), 1);
        MTLSize threadgroup = MTLSizeMake(16, 16, 1);
        [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        release_refs();
        if (command_buffer.status == MTLCommandBufferStatusError) {
            throw std::runtime_error(std::string("znn metal: texture conversion failed: ")
                                     + (command_buffer.error ? command_buffer.error.localizedDescription.UTF8String
                                                             : "unknown error"));
        }
    } catch (...) {
        release_refs();
        throw;
    }
}

} // namespace metal_backend
} // namespace znn

#endif // __APPLE__ && ZNN_METAL
