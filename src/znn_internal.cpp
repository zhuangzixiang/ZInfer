// ============================================================================
// znn_internal.cpp — znn.hpp 的实现支撑
// (引擎在 autograd/op_dispatcher; 层/优化器在各自目录; 算子在 operators/)
// ============================================================================
#include "znn_internal.hpp"
#include "cpu_memory.hpp"
#include "cpu_layout.hpp"
#include "backend_slots.hpp"

#include "autograd.hpp"
#include "op_dispatcher.hpp"
#include "operators/shared.hpp"
#include "cpu_parallel.hpp"   // omp(C1.2 线程统一, _OPENMP 门控)
#include <Eigen/Core>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace znn {
CpuPlanStats Runtime::cpu_plan_stats() {
    auto result=onednn::plan_stats();result.layout_materializations=CpuLayout::materializations();return result;
}

namespace impl {

// 视图(src 任意 strided) → dst(连续)逐元素紧凑拷贝, 只经公共访问器
void copy_view_to(const Tensor& src, Tensor& dst) {
    long long ss[8], ds[8], sh[8];        // 原生双步长拷贝(dst 可为非连续视图)
    const int rank = (int)dst.dim_count();
    for (int d = 0; d < rank; ++d) {
        ss[d] = src.strides()[d];
        ds[d] = dst.strides()[d];
        sh[d] = dst.size(d);
    }
    strided_copy_dispatch(src, dst, rank, ss, ds, sh, dst.numel());
}

} // namespace impl

// ============================================================ 内部小工具

size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::F32:
        case DType::I32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I64: return 8;
        case DType::U8: return 1;
        default: throw std::runtime_error("znn: unknown dtype");
    }
}

namespace {
uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (uint32_t(e) << 10) | (m >> 13));
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u;
    if (e == 0) u = s;
    else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e - 15 + 127) << 23) | (m << 13);
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x8000u) >> 16);
}
float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
}

void check_cpu(Device device) {
    if (device != Device::CPU) {
        throw std::runtime_error("znn: device not built in (GPU 里程碑)");
    }
}

// ---- 按设备路由的内存原语(未编入后端经 CALL 宏抛错, 理论不可达) ----
void device_copy_h2d(Device d, void* dst, const void* src, size_t bytes) {
    switch (d) {
    case Device::CUDA:
        ZNN_CUDA_CALL(cuda_backend::copy_host_to_device(dst, src, bytes)); return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::copy_host_to_device(dst, src, bytes)); return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::copy_host_to_device(dst, src, bytes)); return;
    default: std::memcpy(dst, src, bytes);
    }
}
void device_copy_d2h(Device d, void* dst, const void* src, size_t bytes) {
    switch (d) {
    case Device::CUDA:
        ZNN_CUDA_CALL(cuda_backend::copy_device_to_host(dst, src, bytes)); return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::copy_device_to_host(dst, src, bytes)); return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::copy_device_to_host(dst, src, bytes)); return;
    default: std::memcpy(dst, src, bytes);
    }
}

void device_copy_d2h_off(Device d, void* dst, const void* src, size_t soff,
                         size_t bytes) {
    switch (d) {
    case Device::CUDA:   // 设备指针可算术
        ZNN_CUDA_CALL(cuda_backend::copy_device_to_host(
            dst, static_cast<const char*>(src) + soff, bytes));
        return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::copy_device_to_host_off(dst, src, soff,
                                                               bytes));
        return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::copy_device_to_host_off(dst, src, soff,
                                                             bytes));
        return;
    default: std::memcpy(dst, static_cast<const char*>(src) + soff, bytes);
    }
}
void device_copy_d2d(Device d, void* dst, const void* src, size_t bytes) {
    // 注意: 本原语不做视图偏移(基址到基址); 视图拷贝由调用方折算
    switch (d) {
    case Device::CUDA:
        ZNN_CUDA_CALL(cuda_backend::copy_device_to_device(dst, src, bytes)); return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::copy_device_to_device(dst, src, bytes)); return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::copy_device_to_device(dst, src, bytes)); return;
    default: std::memcpy(dst, src, bytes);
    }
}
void device_memset0(Device d, void* p, size_t bytes) {
    switch (d) {
    case Device::CUDA:
        ZNN_CUDA_CALL(ZNN_CUDA_K(memset0_cuda)(p, bytes)); return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::memset0(p, bytes)); return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::memset0(p, bytes)); return;
    default: std::memset(p, 0, bytes);
    }
}

// 见头文件声明: dst 连续, src 任意 strided 视图
void Tensor::Impl::copy_elements(const Tensor::Impl* src, Tensor::Impl* dst) {
    if (src->device != Device::CPU || dst->device != Device::CPU) {
        if (src->device != dst->device) {
            throw std::runtime_error("znn: cross-device copy must go through to_device");
        }
        if (src->is_contiguous()) {
            if (src->device == Device::CUDA) {   // 设备指针可算术
                device_copy_d2d(Device::CUDA, dst->storage->data(),
                                static_cast<const char*>(src->storage->data())
                                    + src->offset * dtype_size(src->dtype),
                                dst->nbytes());
                return;
            }
            // Metal/Vulkan: 偏移经双步长拷贝的 raw 形态折叠(绑定层偏移)
            long long total = 1;
            const int rank = (int)dst->shape.rank;
            long long ss[8], ds[8], sh[8];
            for (int d = 0; d < rank; ++d) {
                ss[d] = src->strides[d];
                ds[d] = dst->strides[d];
                sh[d] = dst->shape.dims[d];
                total *= dst->shape.dims[d];
            }
            strided_copy_raw(src->device, src->storage->data(), src->offset,
                             dst->storage->data(), dst->offset,
                             rank, ss, ds, sh, total);
            return;
        }
        // 非连续视图(转置/切片): 按步长收集(此前扁平 memcpy 静默拷错 —— 存量 bug)
        if (src->dtype != DType::F32) {
            throw std::runtime_error("znn: clone of non-contiguous non-F32 on GPU");
        }
        long long ss[8], ds[8], sh[8], total = 1;
        const int rank = (int)dst->shape.rank;
        for (int d = 0; d < rank; ++d) {
            ss[d] = src->strides[d];
            ds[d] = dst->strides[d];
            sh[d] = dst->shape.dims[d];
            total *= dst->shape.dims[d];
        }
        strided_copy_raw(src->device, src->storage->data(), src->offset,
                         dst->storage->data(), dst->offset,
                         rank, ss, ds, sh, total);
        return;
    }
    const int64_t total = static_cast<int64_t>(dst->nbytes() / dtype_size(dst->dtype));
    const size_t esz = dtype_size(dst->dtype);
    char* out = static_cast<char*>(dst->storage->data());
    const char* base = static_cast<const char*>(src->storage->data());
    if (src->is_contiguous()) {
        std::memcpy(out, base + src->offset * esz, dst->nbytes());
        return;
    }
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int64_t rank = dst->shape.rank;
    for (int64_t i = 0; i < total; ++i) {
        int64_t off = src->offset;
        for (int64_t d = 0; d < rank; ++d) {
            off += idx[d] * src->strides[d];
        }
        std::memcpy(out + i * esz, base + off * esz, esz);
        for (int64_t d = rank - 1; d >= 0; --d) {          // 行主序推进多下标
            if (++idx[d] < dst->shape.dims[d]) break;
            idx[d] = 0;
        }
    }
}

namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(std::string("znn: ") + what);
    }
}

int64_t normalize_index(int64_t index, int64_t rank) {
    int64_t i = index < 0 ? index + rank : index;
    if (i < 0 || i >= rank) {
        throw std::runtime_error("znn: shape index out of range");
    }
    return i;
}

} // namespace

// ============================================================ Shape 方法

Shape::Shape(std::initializer_list<int64_t> dims) {
    if (dims.size() > 8) {
        throw std::runtime_error("znn: shape rank > 8");
    }
    int64_t i = 0;
    for (int64_t d : dims) {
        this->dims[i++] = d;
    }
    rank = i;
}

int64_t& Shape::operator[](int64_t index) {
    return dims[normalize_index(index, rank)];
}

int64_t Shape::operator[](int64_t index) const {
    return dims[normalize_index(index, rank)];
}

bool Shape::operator==(const Shape& other) const {
    if (rank != other.rank) return false;
    for (int64_t d = 0; d < rank; ++d) {
        if (dims[d] != other.dims[d]) return false;
    }
    return true;
}

// ============================================================ Storage

Storage* Storage::create(size_t bytes, Device device) {
    if (device == Device::CUDA) {
        if (!ZNN_CUDA_AVAIL()) {
            throw std::runtime_error("znn: CUDA device not available");
        }
        Storage* s = new Storage(bytes, device);
        if (bytes > 0) {
            s->data_ = ZNN_CUDA_CALLV(void*, ZNN_CUDA_K(alloc)(bytes));
        }
        return s;
    }
    if (device == Device::Vulkan) {
        if (!ZNN_VULKAN_AVAIL()) {
            throw std::runtime_error("znn: Vulkan device not available");
        }
        Storage* s = new Storage(bytes, device);
        if (bytes > 0) {
            s->data_ = ZNN_VULKAN_CALLV(void*, ZNN_VULKAN_K(alloc)(bytes));
        }
        return s;
    }
    if (device == Device::Metal) {
        if (!ZNN_METAL_AVAIL()) {
            throw std::runtime_error("znn: Metal device not available");
        }
        Storage* s = new Storage(bytes, device);
        if (bytes > 0) {
            s->data_ = ZNN_METAL_CALLV(void*, ZNN_METAL_K(alloc)(bytes));
        }
        return s;
    }
    check_cpu(device);
    Storage* s = new Storage(bytes, device);
    if (bytes > 0) {
        s->data_ = cpu_acquire(bytes);    // 未初始化, 调用方负责填充
    }
    return s;
}

Storage::Storage(size_t bytes, Device device)
    : refcount_(1), data_(nullptr), bytes_(bytes), device_(device) {
}

Storage::~Storage() {
    if (!data_) {
        return;
    }
    if (device_ == Device::CUDA) {
        ZNN_CUDA_CALL(cuda_backend::free(data_));
    } else if (device_ == Device::Vulkan) {
        ZNN_VULKAN_CALL(vulkan_backend::free(data_));
    } else if (device_ == Device::Metal) {
        ZNN_METAL_CALL(metal_backend::free(data_));
    } else {
        cpu_release(data_, bytes_);
    }
}

Storage* Storage::retain() {
    ++refcount_;
    return this;
}

void Storage::release() {
    if (--refcount_ == 0) {
        delete this;
    }
}

// ============================================================ Tensor::Impl

Tensor::Impl* Tensor::Impl::create(const Shape& shape, DType dtype, Device device) {
    require(shape.rank <= 8, "shape rank > 8");
    Impl* im = new Impl();
    im->shape = shape;
    im->dtype = dtype;
    im->device = device;
    int64_t stride = 1;
    for (int64_t d = shape.rank - 1; d >= 0; --d) {        // row-major 步长
        im->strides[d] = stride;
        stride *= shape.dims[d];
    }
    im->storage = Storage::create(static_cast<size_t>(stride) * dtype_size(dtype), device);
    return im;
}

Tensor::Impl* Tensor::Impl::retain() {
    ++refcount;
    return this;
}

void Tensor::Impl::release() {
    if (--refcount == 0) {
        delete this;    // ~Impl 递归释放 grad(Tensor 成员)与 storage
    }
}



Tensor::Impl::~Impl() {
    if (storage) {
        storage->release();
    }
}

Tensor::Impl* Tensor::Impl::make_view(const Impl* src, const Shape& shape,
                                      const int64_t (&strides)[8], int64_t offset) {
    if(src->storage)src->storage->data(); // Public views always alias row-major storage.
    Impl* v = new Impl();
    v->storage = src->storage ? src->storage->retain() : nullptr;
    v->offset = offset;
    v->shape = shape;
    for (int64_t d = 0; d < 8; ++d) {
        v->strides[d] = strides[d];
    }
    v->dtype = src->dtype;
    v->device = src->device;
    return v;
}

bool Tensor::Impl::is_contiguous() const {
    int64_t expect = 1;
    for (int64_t d = shape.rank - 1; d >= 0; --d) {
        if (shape.dims[d] != 1 && strides[d] != expect) {
            return false;
        }
        expect *= shape.dims[d];
    }
    return true;
}

size_t Tensor::Impl::nbytes() const {
    int64_t n = 1;
    for (int64_t d = 0; d < shape.rank; ++d) {
        n *= shape.dims[d];
    }
    return static_cast<size_t>(n) * dtype_size(dtype);
}

// ============================================================ 句柄生命周期

Tensor::Tensor()
    : impl_(nullptr) {
}

Tensor::Tensor(const Tensor& other)
    : impl_(other.impl_ ? other.impl_->retain() : nullptr) {
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        if (impl_) impl_->release();
        impl_ = other.impl_ ? other.impl_->retain() : nullptr;
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : impl_(other.impl_) {
    other.impl_ = nullptr;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (impl_) impl_->release();
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

Tensor::~Tensor() {
    if (impl_) impl_->release();
}

// ============================================================ 创建

Tensor Tensor::empty(Shape shape, DType dtype, Device device) {
    Tensor t;
    t.impl_ = Tensor::Impl::create(shape, dtype, device);
    return t;
}

Tensor Tensor::zeros(Shape shape, DType dtype, Device device) {
    Tensor t = Tensor::empty(shape, dtype, device);
    device_memset0(device, t.impl_->storage->data(), t.impl_->nbytes());
    return t;
}

Tensor Tensor::ones(Shape shape, DType dtype, Device device) {
    if (dtype == DType::F16 || dtype == DType::BF16) {
        return Tensor::ones(shape, DType::F32, device).to_dtype(dtype);
    }
    if(dtype==DType::F32)return Tensor::full(shape,1.,dtype,device);
    Tensor t = Tensor::empty(shape, dtype, Device::CPU);
    if (dtype == DType::F32) {
        float* p = t.data<float>();
        for (int64_t i = 0; i < t.numel(); ++i) p[i] = 1.f;
    } else if (dtype == DType::I64) {
        int64_t* p = t.data<int64_t>();
        for (int64_t i = 0; i < t.numel(); ++i) p[i] = 1;
    } else {
        throw std::runtime_error("znn: ones supports F32/I64 in v1");
    }
    return device == Device::CPU ? t : t.to_device(device);
}

Tensor Tensor::full(Shape shape, double value, DType dtype, Device device) {
    if (dtype == DType::F16 || dtype == DType::BF16) {
        return Tensor::full(shape, value, DType::F32, device).to_dtype(dtype);
    }
    require(dtype == DType::F32, "full supports floating types");
    Tensor t = Tensor::empty(shape, dtype, device);
    if(t.numel()==0)return t;
    if(device!=Device::CPU) {
        switch(device) {
        case Device::CUDA: ZNN_CUDA_CALL(cuda_backend::fill_f32(gpu_handle(t),size_t(t.numel()),float(value)));break;
        case Device::Vulkan: ZNN_VULKAN_CALL(vulkan_backend::fill_f32(gpu_handle(t),size_t(t.numel()),float(value)));break;
        case Device::Metal: ZNN_METAL_CALL(metal_backend::fill_f32(gpu_handle(t),size_t(t.numel()),float(value)));break;
        default: throw std::runtime_error("Unsupported fill device");
        }
        return t;
    }
    float* p = t.data<float>();
    for (int64_t i = 0; i < t.numel(); ++i) {
        p[i] = static_cast<float>(value);
    }
    return device == Device::CPU ? t : t.to_device(device);
}

Tensor Tensor::from_host(const void* data, Shape shape, DType dtype, Device device) {
    Tensor t = Tensor::empty(shape, dtype, device);
    if (t.numel() > 0) {
        device_copy_h2d(device, t.impl_->storage->data(), data, t.impl_->nbytes());
    }
    return t;
}

Tensor Tensor::from_texture(const void* texture, TextureFormat format, Device device) {
    require(texture != nullptr, "from_texture: null texture");
    const int value = static_cast<int>(format);
    require(value >= 0 && value <= 11, "from_texture: unsupported format");
    const int order = value % 4;
    const int component = value / 4;
    const int channels = order >= 2 ? 4 : 3;
    const DType dtype = component == 0 ? DType::U8
                      : component == 1 ? DType::I32 : DType::F32;
    int width = 0;
    int height = 0;
    if (device == Device::CUDA) {
#if defined(_WIN32) && defined(ZNN_CUDA)
        require(cuda_backend::d3d11_texture_size(texture, width, height),
                "from_texture: invalid D3D11 texture");
        Shape shape;
        shape.rank = 4;
        shape.dims[0] = 1;
        shape.dims[1] = channels;
        shape.dims[2] = height;
        shape.dims[3] = width;
        Tensor t = Tensor::empty(shape, dtype, device);
        cuda_backend::from_d3d11_texture(texture, t.impl_->storage->data(),
                                         width, height, value);
        return t;
#else
        throw std::runtime_error("from_texture: CUDA backend unavailable");
#endif
    }
    if (device == Device::Metal) {
#if defined(__APPLE__) && defined(ZNN_METAL)
        require(metal_backend::cvpixelbuffer_size(texture, width, height),
                "from_texture: invalid CVPixelBuffer");
        Shape shape;
        shape.rank = 4;
        shape.dims[0] = 1;
        shape.dims[1] = channels;
        shape.dims[2] = height;
        shape.dims[3] = width;
        Tensor t = Tensor::empty(shape, dtype, device);
        metal_backend::from_cvpixelbuffer(texture, t.impl_->storage->data(),
                                          width, height, value);
        return t;
#else
        throw std::runtime_error("from_texture: Metal backend unavailable");
#endif
    }
    throw std::runtime_error("from_texture: only CUDA/Metal devices are supported");
}

// ============================================================ 元信息

const Shape& Tensor::shape() const {
    require(impl_, "empty tensor");
    return impl_->shape;
}

Tensor::operator bool() const {
    return impl_ != nullptr;
}

int64_t Tensor::size(int64_t dim) const {
    require(impl_, "empty tensor");
    return impl_->shape[dim];
}

int64_t Tensor::numel() const {
    require(impl_, "empty tensor");
    int64_t n = 1;
    for (int64_t d = 0; d < impl_->shape.rank; ++d) {
        n *= impl_->shape.dims[d];
    }
    return n;
}

int64_t Tensor::dim_count() const {
    require(impl_, "empty tensor");
    return impl_->shape.rank;
}

DType Tensor::dtype() const {
    require(impl_, "empty tensor");
    return impl_->dtype;
}

Device Tensor::device() const {
    require(impl_, "empty tensor");
    return impl_->device;
}

const int64_t* Tensor::strides() const {
    require(impl_, "empty tensor");
    return impl_->strides;
}

bool Tensor::is_contiguous() const {
    require(impl_, "empty tensor");
    return impl_->is_contiguous();
}

// ============================================================ 视图

Tensor Tensor::view(Shape shape) const {
    require(impl_, "empty tensor");
    require(impl_->is_contiguous(), "view requires contiguous storage");
    return reshape(shape);
}

Tensor Tensor::reshape(Shape shape) const {
    require(impl_, "empty tensor");
    if (Runtime::grad_enabled() && impl_->requires_grad) {
        return reshape_for_autograd(*this, shape);   // 训练态: 材料化+逆梯度
    }
    if (!impl_->is_contiguous()) {
        return clone().reshape(shape);              // 非连续: 紧凑化后重试
    }
    const int64_t total = numel();
    int64_t got = 1;
    int64_t infer_at = -1;
    for (int64_t d = 0; d < shape.rank; ++d) {
        if (shape.dims[d] == -1) {
            require(infer_at < 0, "reshape: at most one -1");
            infer_at = d;
        } else {
            got *= shape.dims[d];
        }
    }
    if (infer_at >= 0) {
        require(total % got == 0, "reshape: size mismatch");
        shape.dims[infer_at] = total / got;
        got = total;
    }
    require(got == total, "reshape: size mismatch");
    int64_t strides[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t s = 1;
    for (int64_t d = shape.rank - 1; d >= 0; --d) {
        strides[d] = s;
        s *= shape.dims[d];
    }
    Tensor t;
    t.impl_ = Tensor::Impl::make_view(impl_, shape, strides, impl_->offset);
    return t;
}

Tensor Tensor::flatten(int64_t start_dim, int64_t end_dim) const {
    require(impl_, "empty tensor");
    const Shape& sp = impl_->shape;
    const int64_t a = normalize_index(start_dim, sp.rank);
    const int64_t b = normalize_index(end_dim, sp.rank);
    require(a <= b, "flatten: dim range invalid");
    Shape out;
    for (int64_t d = 0; d < a; ++d) out.dims[out.rank++] = sp.dims[d];
    int64_t n = 1;
    for (int64_t d = a; d <= b; ++d) n *= sp.dims[d];
    out.dims[out.rank++] = n;
    for (int64_t d = b + 1; d < sp.rank; ++d) out.dims[out.rank++] = sp.dims[d];
    return reshape(out);
}

Tensor Tensor::squeeze(int64_t dim) const {
    require(impl_, "empty tensor");
    const Shape& sp = impl_->shape;
    Shape out;
    if (dim == -1) {                                       // 去掉所有长度 1 的维
        for (int64_t d = 0; d < sp.rank; ++d) {
            if (sp.dims[d] != 1) out.dims[out.rank++] = sp.dims[d];
        }
    } else {
        const int64_t i = normalize_index(dim, sp.rank);
        require(sp.dims[i] == 1, "squeeze: dim is not 1");
        for (int64_t d = 0; d < sp.rank; ++d) {
            if (d != i) out.dims[out.rank++] = sp.dims[d];
        }
    }
    return reshape(out);
}

Tensor Tensor::unsqueeze(int64_t dim) const {
    require(impl_, "empty tensor");
    const Shape& sp = impl_->shape;
    const int64_t i = normalize_index(dim, sp.rank + 1);
    Shape out;
    for (int64_t d = 0; d < i; ++d) out.dims[out.rank++] = sp.dims[d];
    out.dims[out.rank++] = 1;
    for (int64_t d = i; d < sp.rank; ++d) out.dims[out.rank++] = sp.dims[d];
    return reshape(out);
}

Tensor Tensor::slice(int64_t dim, int64_t begin, int64_t end) const {
    require(impl_, "empty tensor");
    if (Runtime::grad_enabled() && impl_->requires_grad) {
        return slice_for_autograd(*this, dim, begin, end);   // 训练态: 材料化+散射梯度
    }
    const Shape& sp = impl_->shape;
    const int64_t d = normalize_index(dim, sp.rank);
    require(begin >= 0 && end <= sp.dims[d] && begin < end, "slice: range invalid");
    Shape shape = sp;
    shape.dims[d] = end - begin;
    int64_t strides[8];
    for (int64_t k = 0; k < 8; ++k) strides[k] = impl_->strides[k];
    Tensor t;
    t.impl_ = Tensor::Impl::make_view(impl_, shape, strides,
                                      impl_->offset + begin * impl_->strides[d]);
    return t;
}

Tensor Tensor::transpose(int64_t d0, int64_t d1) const {
    require(impl_, "empty tensor");
    if (Runtime::grad_enabled() && impl_->requires_grad) {
        return transpose_for_autograd(*this, d0, d1);   // 训练态: 材料化+逆梯度
    }
    const Shape& sp = impl_->shape;
    const int64_t a = normalize_index(d0, sp.rank);
    const int64_t b = normalize_index(d1, sp.rank);
    require(a != b, "transpose: dims must differ");
    Shape shape = sp;
    int64_t strides[8];
    for (int64_t k = 0; k < 8; ++k) strides[k] = impl_->strides[k];
    shape.dims[a] = sp.dims[b];
    shape.dims[b] = sp.dims[a];
    strides[a] = impl_->strides[b];
    strides[b] = impl_->strides[a];
    Tensor t;
    t.impl_ = Tensor::Impl::make_view(impl_, shape, strides, impl_->offset);
    return t;
}

Tensor Tensor::permute(std::initializer_list<int64_t> dims) const {
    require(impl_, "empty tensor");
    if (Runtime::grad_enabled() && impl_->requires_grad) {
        return permute_for_autograd(*this, dims);       // 训练态: 材料化+逆排列梯度
    }
    const Shape& sp = impl_->shape;
    require(static_cast<int64_t>(dims.size()) == sp.rank, "permute: rank mismatch");
    Shape shape;
    shape.rank = sp.rank;
    int64_t strides[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t d = 0;
    for (int64_t k : dims) {
        const int64_t i = normalize_index(k, sp.rank);
        shape.dims[d] = sp.dims[i];
        strides[d] = impl_->strides[i];
        ++d;
    }
    Tensor t;
    t.impl_ = Tensor::Impl::make_view(impl_, shape, strides, impl_->offset);
    return t;
}

// ============================================================ 设备/拷贝

void Tensor::copy_from(const Tensor& src) {
    require(impl_, "empty tensor");
    require(src.impl_, "empty src");
    require(impl_->device == src.impl_->device && impl_->dtype == src.impl_->dtype,
            "copy_from: device/dtype mismatch");
    require(impl_->shape == src.impl_->shape, "copy_from: shape mismatch");
    Tensor s = src.impl_->is_contiguous() ? src : src.clone();
    device_copy_d2d(impl_->device,
                    static_cast<char*>(impl_->storage->data()) + impl_->offset * dtype_size(impl_->dtype),
                    static_cast<const char*>(s.impl_->storage->data())
                        + s.impl_->offset * dtype_size(s.impl_->dtype),
                    impl_->nbytes());
}

Tensor Tensor::to_device(Device device) const {
    require(impl_, "empty tensor");
    if (impl_->device == device) {
        return *this;                                      // 同设备: 共享返回(~1ns)
    }
    const Device from = impl_->device;
    if (from != Device::CPU && device != Device::CPU) {     // 跨后端: 借道 CPU
        return to_device(Device::CPU).to_device(device);
    }
    Tensor t = Tensor::empty(impl_->shape, impl_->dtype, device);
    const size_t esz = dtype_size(impl_->dtype);
    if (from == Device::CPU) {
        Tensor src = impl_->is_contiguous() ? *this : clone();
        // 视图: 源取 基址+元素偏移(宿主指针合法), 目标新存储偏移 0
        device_copy_h2d(device, t.impl_->storage->data(),
                        static_cast<const char*>(src.impl_->storage->data())
                            + src.impl_->offset * esz,
                        t.impl_->nbytes());
    } else {
        // 视图偏移经原语折算(mapped/设备指针上) —— GPU 句柄不可指针算术
        device_copy_d2h_off(from, t.impl_->storage->data(),
                            impl_->storage->data(), impl_->offset * esz,
                            impl_->nbytes());
    }
    // 搬运保留求导标志(叶参数迁移场景; 数据纯拷贝不带图, 梯度独立累积)
    if (impl_->requires_grad) t.requires_grad(true);
    return t;
}

Tensor Tensor::to_dtype(DType dtype) const {
    require(impl_, "empty tensor");
    if (dtype == impl_->dtype) return *this;
    Tensor cpu = impl_->device == Device::CPU ? *this : to_device(Device::CPU);
    Tensor out = Tensor::empty(cpu.shape(), dtype, Device::CPU);
    const int64_t n = cpu.numel();
    const float* fp = cpu.dtype() == DType::F32 ? cpu.data<float>() : nullptr;
    const uint16_t* hp = (cpu.dtype() == DType::F16 || cpu.dtype() == DType::BF16)
        ? cpu.data<uint16_t>() : nullptr;
    auto value = [&](int64_t i) {
        if (cpu.dtype() == DType::F32) return fp[i];
        if (cpu.dtype() == DType::F16) return f16_to_f32(hp[i]);
        if (cpu.dtype() == DType::BF16) return bf16_to_f32(hp[i]);
        throw std::runtime_error("znn: dtype conversion requires floating input");
    };
    if (dtype == DType::F32) {
        float* p = out.data<float>();
        for (int64_t i = 0; i < n; ++i) p[i] = value(i);
    } else if (dtype == DType::F16 || dtype == DType::BF16) {
        uint16_t* p = out.data<uint16_t>();
        for (int64_t i = 0; i < n; ++i) {
            const float v = value(i);
            p[i] = dtype == DType::F16 ? f32_to_f16(v) : f32_to_bf16(v);
        }
    } else {
        throw std::runtime_error("znn: unsupported floating dtype conversion");
    }
    return impl_->device == Device::CPU ? out : out.to_device(impl_->device);
}

int64_t Tensor::storage_offset() const {
    return impl_ ? impl_->offset : 0;
}

Tensor Tensor::clone() const {
    require(impl_, "empty tensor");
    if (!Runtime::grad_enabled()) {              // [diag] 反向期内部材料化: 直拷
        Tensor t = Tensor::empty(impl_->shape, impl_->dtype, impl_->device);
        Impl::copy_elements(impl_, t.impl_);
        return t;
    }
    // 经派发器: 可微(建图) + 全后端原生拷贝(strided copy 按设备派发)
    const Tensor* ins[1] = {this};
    return OpDispatcher::instance().run(&g_clone_operator,
                                        Span<const Tensor*>(ins, 1), nullptr);
}

// ============================================================ 数据读取

// ---- 数据指针: 设备×请求类型匹配才非空(调用方判空) ----
// CPU: 宿主缓冲(含视图偏移); CUDA: 显存地址(设备指针语义, 含偏移);
// Metal/Vulkan: 裸句柄(不做偏移算术 —— 句柄不可算术, 子缓冲由绑定层处理)
template <class T>
T* Tensor::data() const {
    if constexpr (std::is_same<T, float>::value || std::is_same<T, uint16_t>::value
                  || std::is_same<T, int64_t>::value || std::is_same<T, uint8_t>::value
                  || std::is_same<T, int32_t>::value) {
        const DType want = std::is_same<T, float>::value ? DType::F32
            : std::is_same<T, uint16_t>::value ? DType::F16
            : std::is_same<T, uint8_t>::value ? DType::U8
            : std::is_same<T, int32_t>::value ? DType::I32 : DType::I64;
        if (!impl_ || !impl_->storage || impl_->device != Device::CPU
            || (impl_->dtype != want && !(std::is_same<T, uint16_t>::value
                && impl_->dtype == DType::BF16))) {
            return nullptr;
        }
        return static_cast<T*>(impl_->storage->data()) + impl_->offset;
    } else if constexpr (std::is_same<T, Tensor::CudaDataPtr>::value) {
        if (!impl_ || !impl_->storage || impl_->device != Device::CUDA) {
            return nullptr;
        }
        return reinterpret_cast<T*>(static_cast<char*>(impl_->storage->data())
                                    + impl_->offset * dtype_size(impl_->dtype));
    } else if constexpr (std::is_same<T, Tensor::MetalDataPtr>::value
                         || std::is_same<T, Tensor::VulkanDataPtr>::value) {
        if (!impl_ || !impl_->storage
            || impl_->device != (std::is_same<T, Tensor::MetalDataPtr>::value
                                     ? Device::Metal : Device::Vulkan)) {
            return nullptr;
        }
        return reinterpret_cast<T*>(impl_->storage->data());
    } else {
        static_assert(!sizeof(T),
                      "data<T>: T must be float/uint16_t/int64_t/uint8_t/int32_t/"
                      "CudaDataPtr/MetalDataPtr/VulkanDataPtr");
    }
}

template <class T>
T Tensor::item() const {
    require(impl_, "empty tensor");
    require(numel() == 1, "item on non-scalar");
    if (impl_->device != Device::CPU) {          // GPU: 同步拷回单值(含视图偏移)
        T v;
        device_copy_d2h_off(impl_->device, &v, impl_->storage->data(),
                            impl_->offset * dtype_size(impl_->dtype), sizeof(T));
        return v;
    }
    const T* p = data<T>();
    if (!p) {
        throw std::runtime_error("znn: item dtype mismatch");
    }
    return *p;
}

// 显式实例化带导出: DLL 消费者链接数据读取原语(缺失则外部不可链接)
template ZNN_API float*                Tensor::data<float>() const;
template ZNN_API int64_t*              Tensor::data<int64_t>() const;
template ZNN_API uint16_t*             Tensor::data<uint16_t>() const;
template ZNN_API uint8_t*              Tensor::data<uint8_t>() const;
template ZNN_API int32_t*              Tensor::data<int32_t>() const;
template ZNN_API Tensor::CudaDataPtr*  Tensor::data<Tensor::CudaDataPtr>() const;
template ZNN_API Tensor::MetalDataPtr* Tensor::data<Tensor::MetalDataPtr>() const;
template ZNN_API Tensor::VulkanDataPtr* Tensor::data<Tensor::VulkanDataPtr>() const;
template ZNN_API float    Tensor::item<float>() const;
template ZNN_API int64_t  Tensor::item<int64_t>() const;

// ============================================================ 自动求导

void Tensor::requires_grad(bool yes) {
    if (yes && impl_ && impl_->dtype != DType::F32) {
        // 非 F32(如 I64 indices)无梯度语义; 此前静默跳过累加, 现明确报错
        throw std::runtime_error("znn: requires_grad only supports F32 tensors in v1");
    }
    require(impl_, "empty tensor");
    impl_->requires_grad = yes;
}

bool Tensor::requires_grad() const {
    require(impl_, "empty tensor");
    return impl_->requires_grad;
}

Tensor& Tensor::grad() {
    require(impl_, "empty tensor");
    if (!impl_->grad) {                                    // 惰性分配, 零初始化
        impl_->grad = Tensor::zeros(impl_->shape, impl_->dtype, impl_->device);
    }
    return impl_->grad;
}

void Tensor::backward() const {
    require(impl_, "empty tensor");
    run_backward(*this);
}

Tensor Tensor::detach() const {
    require(impl_, "empty tensor");
    int64_t strides[8];
    for (int64_t k = 0; k < 8; ++k) strides[k] = impl_->strides[k];
    Tensor t;
    t.impl_ = Tensor::Impl::make_view(impl_, impl_->shape, strides, impl_->offset);
    return t;
}

// ============================================================ Runtime

namespace {
thread_local bool grad_enabled_flag = true;
}

bool Runtime::cpu_onednn_available() { return dynlib::onednn::available_onednn(); }

void Runtime::set_cpu_threads(int n) {
    if (n < 1) return;
    // 一次性语义: 首次调用生效, 之后拒绝修改。
    // 依据(2026-12-10 实测): 启动期(任何并行区之前)设置 4 线程可加速
    // (yolo@128 3.58→3.30ms, unifp@640 96.1→83.4ms, 与 OMP_NUM_THREADS=4 同级);
    // 但运行中途改变线程数会触发 vcomp 队伍收缩后的唤醒风暴
    // (yolo 3.58→62.2ms, unifp 96.1→145.5ms)。锁定首次值可让调用方安全配置。
    static std::atomic<int> locked{0};
    static std::atomic_bool warned{false};
    int current = locked.load(std::memory_order_acquire);
    if (current == n) return;                       // 同值幂等
    if (current != 0) {                             // 已锁定: 忽略并一次性告警
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "[znn] set_cpu_threads(%d) ignored: already locked to %d\n",
                         n, current);
        }
        return;
    }
    if (!locked.compare_exchange_strong(current, n)) {
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "[znn] set_cpu_threads(%d) ignored: already locked\n", n);
        }
        return;
    }
#ifdef _OPENMP
    // znn OMP 区与 dnnl.dll 共享 vcomp140 运行时, 一处设置两端生效
    omp_set_num_threads(n);
#endif
    Eigen::setNbThreads(n);
}

void Runtime::cuda_synchronize() {
#if defined(ZNN_CUDA)
    ZNN_CUDA_K(stream_synchronize)();
#endif
}

bool Runtime::device_available(Device device) {
    if (device == Device::CPU) {
        return true;
    }
    if (device == Device::CUDA) {
        return ZNN_CUDA_AVAIL();
    }
    if (device == Device::Vulkan) {
        return ZNN_VULKAN_AVAIL();
    }
    if (device == Device::Metal) {
        return ZNN_METAL_AVAIL();
    }
    return false;
}

void Runtime::set_precision(Precision p) {
#ifndef ZNN_CUDA
    if (p != Precision::FP32 && p != Precision::AUTO) {
        static bool warned = false;   // 一次性告警(必要例外: 免每步刷屏)
        if (!warned) {
            std::fprintf(stderr,
                         "znn: precision %d affects GPU GEMM only; ignored on CPU build\\n",
                         (int)p);
            warned = true;
        }
    }
#endif
    OpDispatcher::instance().set_precision(p);
}
Precision Runtime::precision() {
    return OpDispatcher::instance().precision();
}

void Runtime::set_grad_enabled(bool yes) {
    grad_enabled_flag = yes;
}

bool Runtime::grad_enabled() {
    return grad_enabled_flag;
}

} // namespace znn
