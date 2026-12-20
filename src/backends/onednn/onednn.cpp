// ============================================================================
// onednn.cpp — oneDNN CPU 原语委托实现
//
// 通用骨架: 连续 F32 张量 → 显式步长 md → primitive_desc(命中 oneDNN
// 内建原语缓存, JIT 只发生一次) → memory 裸指针包裹(零拷贝) → execute+wait。
// 任一步失败即 return false, 调用方回落 Eigen/ref(全算子覆盖铁律)。
// ============================================================================
#include "backends/onednn/onednn.hpp"
#include "dynlib.hpp"
#include "cpu_memory.hpp"
#include "cpu_layout.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <vector>

namespace znn {
namespace onednn {

namespace dn = ::znn::dynlib::onednn;   // 动态加载的 dnnl_* 指针

bool available() {
    return dn::available_onednn();
}

namespace {

constexpr int kMaxDim = 8;

// 引擎/流用 dynlib 的一次性缓存句柄(免每次调用重建 —— 小算子开销大头)
struct Eng {
    dnnl_engine_t p = dn::cached_engine;
    bool ok() const { return p != nullptr; }
};

struct Stm {
    dnnl_stream_t p = dn::cached_stream;
    bool wait() { return dn::stream_wait(p) == dnnl_success; }
    bool ok() const { return p != nullptr; }
};

struct Md {
    dnnl_memory_desc_t p = nullptr;
    ~Md() { if (p) dn::md_destroy(p); }
    // 连续 F32 张量 → 显式步长 md
    bool from(const Tensor& t, bool nhwc=false) {
        if (!t.is_contiguous() || t.dtype() != DType::F32
            || t.dim_count() > kMaxDim || t.dim_count() == 0) {
            return false;
        }
        dnnl_dim_t dims[kMaxDim], strides[kMaxDim];
        for (int d = 0; d < (int)t.dim_count(); ++d) {
            dims[d] = (dnnl_dim_t)t.size(d);
            strides[d] = (dnnl_dim_t)t.strides()[d];
        }
        if(nhwc && t.dim_count()==4) {
            strides[0]=dims[1]*dims[2]*dims[3];strides[1]=1;
            strides[2]=dims[3]*dims[1];strides[3]=dims[1];
        }
        return dn::md_create(&p, (int)t.dim_count(), dims, dnnl_f32, strides)
            == dnnl_success;
    }
};

struct Pd {
    dnnl_primitive_desc_t p = nullptr;
    ~Pd() { if (p) dn::pd_destroy(p); }
};

struct Prim {
    dnnl_primitive_t p = nullptr;
    ~Prim() { if (p) dn::primitive_destroy(p); }
};

struct Mem {
    dnnl_memory_t p = nullptr;
    void* owned=nullptr; size_t bytes=0;
    ~Mem() {
        if (p && dn::memory_destroy_ext) dn::memory_destroy_ext(p);
        cpu_release(owned,bytes);
    }
    bool wrap(const_dnnl_memory_desc_t md, dnnl_engine_t e, void* data) {
        if(data==DNNL_MEMORY_ALLOCATE && dn::md_size) {
            bytes=dn::md_size(md);owned=cpu_acquire(bytes);data=owned;
        }
        return dn::memory_create(&p, md, e, data) == dnnl_success;
    }
};

// "双入单出(+可选 scratchpad/卷积偏置)" 执行器; arg1 指第二输入的参数号
// (逐元素=SRC_1, 卷积/池化=WEIGHTS —— 传错则 query_md 返回空, 静默回落)
bool exec(dnnl_engine_t eng, dnnl_stream_t stm, dnnl_primitive_desc_t pd,
          void* a, void* b, void* y, int arg1 = DNNL_ARG_SRC_1,
          void* bias = nullptr) {
    Prim prim;
    if (dn::primitive_create(&prim.p, pd) != dnnl_success) {
        return false;
    }
    const bool binary_op = b != nullptr;
    if (binary_op
        && dn::pd_query_md(pd, dnnl_query_exec_arg_md, arg1) == nullptr) {
        return false;   // 描述符与参数不符(防御)
    }
    const bool with_bias
        = bias != nullptr && dn::pd_query_md(pd, dnnl_query_exec_arg_md,
                                             DNNL_ARG_BIAS) != nullptr;
    const_dnnl_memory_desc_t sp_md =
        dn::pd_query_md(pd, dnnl_query_scratchpad_md, 0);
    Mem ma, mb, mbias, my, msp;
    if (!ma.wrap(dn::pd_query_md(pd, dnnl_query_exec_arg_md, DNNL_ARG_SRC_0), eng, a)
        || (binary_op
            && !mb.wrap(dn::pd_query_md(pd, dnnl_query_exec_arg_md, arg1), eng, b))
        || (with_bias
            && !mbias.wrap(dn::pd_query_md(pd, dnnl_query_exec_arg_md, DNNL_ARG_BIAS),
                           eng, bias))
        || !my.wrap(dn::pd_query_md(pd, dnnl_query_exec_arg_md, DNNL_ARG_DST), eng, y)
        || (sp_md && !msp.wrap(sp_md, eng, DNNL_MEMORY_ALLOCATE))) {
        return false;   // RAII 全量析构
    }
    dnnl_exec_arg_t args[5];
    int n = 0;
    args[n++] = {DNNL_ARG_SRC_0, ma.p};
    if (binary_op) args[n++] = {arg1, mb.p};
    if (with_bias) args[n++] = {DNNL_ARG_BIAS, mbias.p};
    args[n++] = {DNNL_ARG_DST, my.p};
    if (sp_md) args[n++] = {DNNL_ARG_SCRATCHPAD, msp.p};
    return dn::execute(prim.p, stm, n, args) == dnnl_success
           && dn::stream_wait(stm) == dnnl_success;
}

} // namespace

// ---- 逐元素(9 算子共用; alg 为 dnnl_eltwise_*) ----
bool eltwise(Span<const Tensor*> in, Span<Tensor*> out, int alg,
             float alpha, float beta) {
    if (dn::family_off("eltwise") || !dn::available_onednn()) return false;
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md src, dst;
    const bool packed=CpuLayout::enabled() && CpuLayout::has(*in[0]);
    if (!src.from(*in[0],packed) || !dst.from(*out[0],packed)) return false;
    Pd pd;
    if (dn::eltwise_pd(&pd.p, eng.p, dnnl_forward_inference,
                       (dnnl_alg_kind_t)alg, src.p, dst.p, alpha, beta, nullptr)
        != dnnl_success) {
        return false;
    }
    return exec(eng.p, stm.p, pd.p, packed?CpuLayout::read(*in[0]):in[0]->data<float>(), nullptr,
                packed?CpuLayout::write(*out[0]):out[0]->data<float>());
}

// ---- 二元(4 算子; PyTorch 广播: 右对齐, 1 维步长 0) ----
bool binary(Span<const Tensor*> in, Span<Tensor*> out, int alg) {
    if (dn::family_off("binary") || !dn::available_onednn()) return false;
    const Tensor& a = *in[0];
    const Tensor& b = *in[1];
    const Tensor& y = *out[0];
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()
        || a.dim_count() == 0 || b.dim_count() == 0
        || y.dim_count() > kMaxDim) {
        return false;
    }
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md ma, mb, my;
    if (!ma.from(a) || !my.from(y)) return false;
    // b 右对齐展开到 y 的秩: 1 长维步长 0(不可广播返回 false)
    dnnl_dim_t bd[kMaxDim], bs[kMaxDim];
    dnnl_dim_t acc = 1;
    const int rank = (int)y.dim_count();
    for (int d = rank - 1; d >= 0; --d) {
        const int64_t bdpos = d - (rank - (int64_t)b.dim_count());
        const int64_t bl = bdpos < 0 ? 1 : b.size(bdpos);
        if (bl != y.size(d) && bl != 1) return false;
        // Keep singleton dimensions: expanding them with zero strides forces
        // oneDNN's slow reference binary implementation on NCHW channel bias.
        bd[d] = (dnnl_dim_t)bl;
        bs[d] = acc;
        acc *= bl;
    }
    if (dn::md_create(&mb.p, rank, bd, dnnl_f32, bs) != dnnl_success) {
        return false;
    }
    Pd pd;
    if (dn::binary_pd(&pd.p, eng.p, (dnnl_alg_kind_t)alg, ma.p, mb.p, my.p,
                      nullptr) != dnnl_success) {
        return false;
    }
    return exec(eng.p, stm.p, pd.p, a.data<float>(), b.data<float>(),
                y.data<float>());
}

// ---- softmax(末维) ----
bool softmax(Span<const Tensor*> in, Span<Tensor*> out, int64_t dim) {
    if (dn::family_off("softmax") || !dn::available_onednn()) return false;
    if (!in[0]->is_contiguous() || !out[0]->is_contiguous()) return false;
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md src, dst;
    if (!src.from(*in[0]) || !dst.from(*out[0])) return false;
    Pd pd;
    if (dim < 0) dim += in[0]->dim_count();
    if (dn::softmax_pd(&pd.p, eng.p, dnnl_forward_inference,
                       (dnnl_alg_kind_t)dnnl_softmax_accurate, src.p, dst.p,
                       (int)dim, nullptr) != dnnl_success) {
        return false;
    }
    return exec(eng.p, stm.p, pd.p, in[0]->data<float>(), nullptr,
                out[0]->data<float>());
}

// ---- GEMM: 行主序 C = A × op(B), 列主序 dnnl_sgemm 映射(同 cuBLAS) ----
bool gemm(const float* A, int lda, const float* B, int ldb,
          float* C, int ldc, int M, int N, int K, bool trans_b) {
    if (dn::family_off("gemm") || !dn::available_onednn()) return false;
    const float alpha = 1.f, beta = 0.f;
    // dnnl_sgemm 本身就是行主序约定(文档明示, 不同于 cuBLAS 列主序):
    // C[M,N] = op(A)[M,K] × op(B)[K,N], lda/ldb/ldc 均为行距。
    // trans_b=true: B 按 [N,K] 行主序传入(权重布局), 经 'T' 用作 [K,N]
    (void)alpha; (void)beta;
    return dn::sgemm('N', trans_b ? 'T' : 'N', M, N, K, 1.f, A, lda, B, ldb,
                     0.f, C, ldc) == dnnl_success;
}

namespace {
// Budget only resident packed weights. Transient activations belong to the
// shared CPU pool, never to an individual plan. Atomic credit spans all layers.
std::atomic<size_t> packed_bytes{0};
std::atomic<size_t> ordinary_hits{0},ordinary_misses{0},prepared_hits{0},prepared_misses{0};
std::atomic<size_t> weight_reorders{0},activation_reorders{0};

// 推理期把卷积权重按"打包一次"保留(训练期权重会变, 仍每次重排)。
// 预算只约束常驻的打包权重; ZNN_CONV_PREPACK_MB 可调(默认 128MB),
// ZNN_NO_CONV_PREPACK=1 关闭。
bool conv_prepack_enabled() {
    static const bool off = std::getenv("ZNN_NO_CONV_PREPACK") != nullptr;
    return !off;
}
size_t packed_budget() {
    static const size_t budget = [] {
        size_t mb = 128;
        if (const char* env = std::getenv("ZNN_CONV_PREPACK_MB")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v > 0 && v <= 1024) mb = size_t(v);
        }
        return mb * 1024 * 1024;
    }();
    return budget;
}

// 权重身份指纹: 指针可能被新模型复用, 采样 32 个位置参与 key, 避免复用陈旧打包权重。
uint64_t weight_fingerprint(const Tensor& w) {
    const float* p = w.data<float>();
    const int64_t n = w.numel();
    uint64_t h = 1469598103934665603ull;
    const int samples = n < 32 ? int(n) : 32;
    for (int i = 0; i < samples; ++i) {
        const int64_t idx = samples <= 1 ? 0 : (int64_t)((int64_t)i * (n - 1) / (samples - 1));
        uint32_t bits = 0;
        std::memcpy(&bits, p + idx, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}
// conv 尾部激活 → oneDNN post_ops(relu=α0; silu=swish α1)。None 或符号
// 缺失返回 nullptr: 前者=默认属性, 后者由调用方回落 Eigen 补激活。
dnnl_primitive_attr_t activation_attr(ConvActivation act) {
    if(act==ConvActivation::None)return nullptr;
    if(!dn::attr_create||!dn::post_ops_create||!dn::post_ops_eltwise
       ||!dn::post_ops_destroy||!dn::attr_set_post_ops||dn::family_off("conv_postops"))
        return nullptr;
    dnnl_primitive_attr_t attr=nullptr;dnnl_post_ops_t po=nullptr;
    const bool relu=act==ConvActivation::Relu;
    if(dn::attr_create(&attr)!=dnnl_success)return nullptr;
    if(dn::post_ops_create(&po)!=dnnl_success
       ||dn::post_ops_eltwise(po,relu?dnnl_eltwise_relu:dnnl_eltwise_swish,
                              relu?0.f:1.f,0.f)!=dnnl_success
       ||dn::attr_set_post_ops(attr,po)!=dnnl_success) {
        dn::post_ops_destroy(po);dn::attr_destroy(attr);return nullptr;
    }
    dn::post_ops_destroy(po);   // set_post_ops 深拷贝, 句柄即可释放
    return attr;
}
// Plans cache only layouts, primitives and bounded temporary memory. Current
// weights are always reordered; inference-only prepacking keeps them resident.
struct ConvPlan {
    Pd pd;
    Prim primitive,rx,rw,ry;
    Mem xe,we,ye,be;
    dnnl_primitive_attr_t attr=nullptr;
    bool has_bias=false;
    bool scratch=false;
    bool direct_x=false, direct_w=false, direct_y=false;
    bool retain_weights=false, weights_ready=false;
    Mem packed_weights;
    size_t bytes=0;
    size_t credit=0;
    bool layout_y=false;
    ~ConvPlan(){if(credit)packed_bytes.fetch_sub(credit);if(attr)dn::attr_destroy(attr);}
    void prepare_weights() {
        if(direct_w)return;
        size_t old=packed_bytes.load();
        const size_t budget=packed_budget();
        while(bytes<=budget-old) {
            if(packed_bytes.compare_exchange_weak(old,old+bytes)) {
                credit=bytes;retain_weights=true;return;
            }
        }
    }
    bool init(const Tensor& x,const Tensor& w,const Tensor* bias,const Tensor& y,
              const Conv2dOptions& o,
              const_dnnl_memory_desc_t xs,const_dnnl_memory_desc_t ws,const_dnnl_memory_desc_t ys) {
        Eng eng;Md xa,wa,ya,ba;
        layout_y=CpuLayout::enabled();
        has_bias=bias!=nullptr;
        dnnl_dim_t xd[4],yd[4],wd[5];for(int i=0;i<4;++i){xd[i]=x.size(i);yd[i]=y.size(i);}
        int rank=4;
        if(o.groups>1){rank=5;wd[0]=o.groups;wd[1]=w.size(0)/o.groups;for(int i=1;i<4;++i)wd[i+1]=w.size(i);}
        else for(int i=0;i<4;++i)wd[i]=w.size(i);
        if(dn::md_tag(&xa.p,4,xd,dnnl_f32,
                      (layout_y&&!std::getenv("ZNN_CPU_CONV_SRCANY"))?dnnl_nhwc:dnnl_format_tag_any)!=dnnl_success
           ||dn::md_tag(&wa.p,rank,wd,dnnl_f32,dnnl_format_tag_any)!=dnnl_success
           ||dn::md_tag(&ya.p,4,yd,dnnl_f32,dnnl_format_tag_any)!=dnnl_success)return false;
        if(has_bias) {
            const dnnl_dim_t bd[1]={w.size(0)},bstride[1]={1};
            if(dn::md_create(&ba.p,1,bd,dnnl_f32,bstride)!=dnnl_success)return false;
        }
        attr=activation_attr(o.activation);
        if(o.activation!=ConvActivation::None&&!attr)return false;   // 符号缺失: 让位回退路径
        dnnl_dim_t st[2]={o.stride[0],o.stride[1]},di[2]={o.dilation[0]-1,o.dilation[1]-1},pad[2]={o.pad[0],o.pad[1]};
        layout_y=CpuLayout::enabled();
        // 实验开关: ZNN_CPU_CONV_ALGO=winograd|auto(JIT 直卷外另择算法提示),
        // ZNN_CPU_CONV_DSTANY=1(dst 放开 any, oneDNN 自选 blocked 后 reorder 回 NHWC)。
        // 非 direct 提示建 pd 失败时回退 direct, 不让计划层承担算法可用性。
        dnnl_alg_kind_t alg=dnnl_convolution_direct;
        if(const char* am=std::getenv("ZNN_CPU_CONV_ALGO")) {
            if(!std::strcmp(am,"winograd"))alg=dnnl_convolution_winograd;
            else if(!std::strcmp(am,"auto"))alg=dnnl_convolution_auto;
        }
        const bool dst_any=layout_y&&std::getenv("ZNN_CPU_CONV_DSTANY")!=nullptr;
        if(dn::conv_pd(&pd.p,eng.p,dnnl_forward_inference,alg,
            xa.p,wa.p,has_bias?ba.p:nullptr,(layout_y&&!dst_any)?ys:ya.p,st,di,pad,pad,attr)!=dnnl_success){
            if(alg==dnnl_convolution_direct&&!dst_any)return false;
            alg=dnnl_convolution_direct;
            if(dn::conv_pd(&pd.p,eng.p,dnnl_forward_inference,alg,
                xa.p,wa.p,has_bias?ba.p:nullptr,layout_y?ys:ya.p,st,di,pad,pad,attr)!=dnnl_success)return false;
        }
        auto query=[&](int arg){return dn::pd_query_md(pd.p,dnnl_query_exec_arg_md,arg);};
        auto ix=query(DNNL_ARG_SRC),iw=query(DNNL_ARG_WEIGHTS),iy=query(DNNL_ARG_DST);
        // Only exact descriptor equality permits aliasing. Missing optional
        // symbols keep the original reorder path; no shape-based assumptions.
        if (dn::md_equal && !dn::family_off("conv_direct")) {
            direct_x = dn::md_equal(xs, ix) != 0;
            direct_w = dn::md_equal(ws, iw) != 0;
            direct_y = dn::md_equal(ys, iy) != 0;
        }
        auto sd=dn::pd_query_md(pd.p,dnnl_query_scratchpad_md,0);scratch=sd!=nullptr;
        bytes=direct_w?0:dn::md_size(iw);
        if(!xe.wrap(xs,eng.p,CpuLayout::read(x))||!we.wrap(ws,eng.p,w.data<float>())||!ye.wrap(ys,eng.p,y.data<float>()))return false;
        if(has_bias&&!be.wrap(query(DNNL_ARG_BIAS),eng.p,bias->data<float>()))return false;
        auto reorder=[&](const_dnnl_memory_desc_t from,const_dnnl_memory_desc_t to,Prim& r){
            Pd rp;return dn::reorder_pd(&rp.p,from,eng.p,to,eng.p,nullptr)==dnnl_success
                        &&dn::primitive_create(&r.p,rp.p)==dnnl_success;
        };
        return (direct_x || reorder(xs,ix,rx))
            && (direct_w || reorder(ws,iw,rw))
            && (direct_y || reorder(iy,ys,ry))
            &&dn::primitive_create(&primitive.p,pd.p)==dnnl_success;
    }
    bool run(const Tensor& x,const Tensor& w,const Tensor* bias,Tensor& y) {
        Stm stm;
        // Retain execution objects, not every layer's full activation buffers.
        // The latter increased process memory by hundreds of MB for ~1% gain.
        Eng eng;Mem xm,wm,ym,sp;
        Mem& weights = retain_weights ? packed_weights : wm;
        auto query=[&](int arg){return dn::pd_query_md(pd.p,dnnl_query_exec_arg_md,arg);};
        auto sd=dn::pd_query_md(pd.p,dnnl_query_scratchpad_md,0);
        if((!direct_x && !xm.wrap(query(DNNL_ARG_SRC),eng.p,DNNL_MEMORY_ALLOCATE))
           ||(!direct_w && !weights.p && !weights.wrap(query(DNNL_ARG_WEIGHTS),eng.p,DNNL_MEMORY_ALLOCATE))
           ||(!direct_y && !ym.wrap(query(DNNL_ARG_DST),eng.p,DNNL_MEMORY_ALLOCATE))
           ||(sd&&!sp.wrap(sd,eng.p,DNNL_MEMORY_ALLOCATE)))return false;
        if(dn::memory_set_handle(xe.p,CpuLayout::read(x))!=dnnl_success
           ||dn::memory_set_handle(we.p,w.data<float>())!=dnnl_success
           ||dn::memory_set_handle(ye.p,layout_y?CpuLayout::write(y):y.data<float>())!=dnnl_success
           ||(has_bias&&(!bias||dn::memory_set_handle(be.p,bias->data<float>())!=dnnl_success)))return false;
        auto reorder=[&](Prim& p,Mem& from,Mem& to){
            dnnl_exec_arg_t args[2]={{DNNL_ARG_FROM,from.p},{DNNL_ARG_TO,to.p}};
            return dn::execute(p.p,stm.p,2,args)==dnnl_success && dn::stream_wait(stm.p)==dnnl_success;
        };
        if(!direct_x){if(!reorder(rx,xe,xm))return false;++activation_reorders;}
        if(!direct_w && (!retain_weights || !weights_ready)) {
            if(!reorder(rw,we,weights))return false;
            ++weight_reorders;
            weights_ready=true;
        }
        // 参数表按需拼装: 无 bias 的 primitive 不递 BIAS 实参
        // (固定槽位时 scratch&&!has_bias 组合会递入空句柄的 BIAS 项)
        dnnl_exec_arg_t args[5];
        int nargs=0;
        args[nargs++]={DNNL_ARG_SRC,direct_x ? xe.p : xm.p};
        args[nargs++]={DNNL_ARG_WEIGHTS,direct_w ? we.p : weights.p};
        if(has_bias)args[nargs++]={DNNL_ARG_BIAS,be.p};
        args[nargs++]={DNNL_ARG_DST,direct_y ? ye.p : ym.p};
        if(scratch)args[nargs++]={DNNL_ARG_SCRATCHPAD,sp.p};
        if(dn::execute(primitive.p,stm.p,nargs,args)!=dnnl_success||dn::stream_wait(stm.p)!=dnnl_success)return false;
        if(direct_y)return true;
        if(!reorder(ry,ym,ye))return false;
        ++activation_reorders;return true;
    }
};
bool conv_layout(const Tensor& x,const Tensor& w,const Tensor* bias,Tensor& y,const Conv2dOptions& o,
                 const_dnnl_memory_desc_t xs,const_dnnl_memory_desc_t ws,const_dnnl_memory_desc_t ys) {
    if(!dn::md_tag || !dn::reorder_pd || !dn::md_size || !dn::memory_set_handle || dn::family_off("conv_layout"))return false;
    struct Entry {std::vector<int64_t> key;std::unique_ptr<ConvPlan> plan;};
    struct Cache {std::list<Entry> lru;};
    thread_local Cache cache;
    std::vector<int64_t> key;
    for(int i=0;i<4;++i){key.push_back(x.size(i));key.push_back(w.size(i));key.push_back(y.size(i));}
    for(int i=0;i<2;++i){key.push_back(o.stride[i]);key.push_back(o.pad[i]);key.push_back(o.dilation[i]);}key.push_back(o.groups);
    key.push_back(CpuLayout::has(x));key.push_back(CpuLayout::enabled());
    key.push_back(bias!=nullptr);key.push_back(int64_t(o.activation));
    // 推理期额外用权重身份区分计划: 打包权重内容与权重张量同寿命, 训练期不启用。
    const bool prepack = conv_prepack_enabled() && !Runtime::grad_enabled();
    if(prepack) {
        key.push_back((int64_t)(intptr_t)w.data<float>());
        key.push_back(w.numel());
        key.push_back((int64_t)weight_fingerprint(w));
    }
    if(!dn::family_off("conv_cache"))for(auto it=cache.lru.begin();it!=cache.lru.end();++it)if(it->key==key){
        ++ordinary_hits;cache.lru.splice(cache.lru.begin(),cache.lru,it);return cache.lru.front().plan->run(x,w,bias,y);
    }
    ++ordinary_misses;
    auto plan=std::make_unique<ConvPlan>();if(!plan->init(x,w,bias,y,o,xs,ws,ys))return false;
    // No resident tensor buffers in ordinary plans. Bound metadata by count;
    // oneDNN's own primitive/JIT cache has its separate library capacity.
    if(dn::family_off("conv_cache"))return plan->run(x,w,bias,y);
    if(prepack)plan->prepare_weights();   // 推理: 打包一次, 后续前向复用
    if(cache.lru.size()>=256)cache.lru.pop_back();
    cache.lru.push_front({std::move(key),std::move(plan)});
    return cache.lru.front().plan->run(x,w,bias,y);
}
}

// Six scales can coexist (e.g. three detection heads at two input resolutions).
// Per-owner LRU bounds metadata; packed weight credit is process-wide.
struct PreparedConv2d::Impl {
    struct Entry {std::vector<int64_t> key;std::unique_ptr<ConvPlan> plan;};
    std::list<Entry> lru;
};
PreparedConv2d::PreparedConv2d() : impl_(new Impl) {}
PreparedConv2d::~PreparedConv2d() = default;
bool PreparedConv2d::run(const Tensor& x, const Tensor& w, const Tensor* bias, Tensor& y,
                         const Conv2dOptions& o, const_dnnl_memory_desc_t xs,
                         const_dnnl_memory_desc_t ws, const_dnnl_memory_desc_t ys) {
    if(!dn::md_tag || !dn::reorder_pd || !dn::md_size || !dn::memory_set_handle
       || dn::family_off("conv_layout") || dn::family_off("conv_prepack"))return false;
    std::vector<int64_t> key;
    for(int i=0;i<4;++i){key.push_back(x.size(i));key.push_back(w.size(i));key.push_back(y.size(i));}
    for(int i=0;i<2;++i){key.push_back(o.stride[i]);key.push_back(o.pad[i]);key.push_back(o.dilation[i]);}
    key.push_back(o.groups);
    key.push_back(CpuLayout::has(x));key.push_back(CpuLayout::enabled());
    key.push_back(bias!=nullptr);key.push_back(int64_t(o.activation));
    for(auto it=impl_->lru.begin();it!=impl_->lru.end();++it)if(it->key==key) {
        ++prepared_hits;
        impl_->lru.splice(impl_->lru.begin(),impl_->lru,it);
        if(impl_->lru.front().plan->run(x,w,bias,y))return true;
        impl_->lru.pop_front();return false;
    }
    ++prepared_misses;
    auto plan=std::make_unique<ConvPlan>();
    if(!plan->init(x,w,bias,y,o,xs,ws,ys))return false;
    if(impl_->lru.size()>=8)impl_->lru.pop_back();
    plan->prepare_weights();
    if(plan->run(x,w,bias,y)) {
        impl_->lru.push_front({std::move(key),std::move(plan)});return true;
    }
    return false;
}

CpuPlanStats plan_stats() {
    return {ordinary_hits.load(),ordinary_misses.load(),prepared_hits.load(),prepared_misses.load(),
        packed_bytes.load(),weight_reorders.load(),activation_reorders.load()};
}

// ---- 卷积: 外部 NCHW/OIHW，内部布局由 oneDNN 选择; bias/激活进内核 ----
bool conv2d(const Tensor& x, const Tensor& w, const Tensor* bias, Tensor& y,
            const Conv2dOptions& o, PreparedConv2d* prepared) {
    if (dn::family_off("conv") || !dn::available_onednn()) return false;
    if (!bias && o.activation == ConvActivation::None
        && CpuLayout::depthwise(x,w,y,o)) return true;   // 深度通道快路不带尾声
    if (x.dim_count() != 4 || w.dim_count() != 4
        || o.dilation[0] != 1 || o.dilation[1] != 1) {
        return false;
    }
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md ms, mw, md, mb;
    // Weights may alias an activation. Materialize them before choosing the
    // source descriptor, otherwise exposing w.data() could invalidate x's tag.
    w.data<float>();
    if(!CpuLayout::enabled())x.data<float>();
    if (!ms.from(x,CpuLayout::has(x)) || !md.from(y,CpuLayout::enabled())) return false;
    if (o.groups > 1) {
        if (!w.is_contiguous()) return false;
        const dnnl_dim_t dims[5] = {o.groups, w.size(0)/o.groups, w.size(1), w.size(2), w.size(3)};
        dnnl_dim_t strides[5]; strides[4] = 1;
        for (int i=3;i>=0;--i) strides[i]=strides[i+1]*dims[i+1];
        if (dn::md_create(&mw.p,5,dims,dnnl_f32,strides)!=dnnl_success) return false;
    } else if (!mw.from(w)) return false;
    if (bias) {
        const dnnl_dim_t bd[1] = {w.size(0)}, bstride[1] = {1};
        if (dn::md_create(&mb.p,1,bd,dnnl_f32,bstride)!=dnnl_success) return false;
    }
    if(prepared && prepared->run(x,w,bias,y,o,ms.p,mw.p,md.p))return true;
    if(conv_layout(x,w,bias,y,o,ms.p,mw.p,md.p))return true;
    // Plain fallback must use descriptors matching public materialized data.
    x.data<float>();y.data<float>();
    Md plain_src,plain_dst;
    if(!plain_src.from(x)||!plain_dst.from(y))return false;
    const dnnl_dim_t st[2] = {(dnnl_dim_t)o.stride[0], (dnnl_dim_t)o.stride[1]};
    const dnnl_dim_t di[2] = {0, 0};
    const dnnl_dim_t pl[2] = {(dnnl_dim_t)o.pad[0], (dnnl_dim_t)o.pad[1]};
    const dnnl_dim_t pr[2] = {(dnnl_dim_t)o.pad[0], (dnnl_dim_t)o.pad[1]};
    dnnl_primitive_attr_t attr = activation_attr(o.activation);
    if (o.activation != ConvActivation::None && !attr) return false;
    Pd pd;
    if (dn::conv_pd(&pd.p, eng.p, dnnl_forward_inference,
                    (dnnl_alg_kind_t)dnnl_convolution_direct, plain_src.p, mw.p,
                    bias ? mb.p : nullptr, plain_dst.p, st, di, pl, pr, attr) != dnnl_success) {
        if (attr) dn::attr_destroy(attr);
        return false;
    }
    const bool ok = exec(eng.p, stm.p, pd.p, x.data<float>(), w.data<float>(),
                         y.data<float>(), DNNL_ARG_WEIGHTS,
                         bias ? bias->data<float>() : nullptr);
    if (attr) dn::attr_destroy(attr);
    return ok;
}

// ---- 池化(空间 2D; avg 除以有效元素数) ----
bool pool2d(const Tensor& x, Tensor& y, Shape kernel, const Pool2dOptions& o,
            bool max_pool) {
    if (dn::family_off("pool") || !dn::available_onednn()) return false;
    if (x.dim_count() != 4) return false;
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md ms, md;
    const bool layout=CpuLayout::enabled() && CpuLayout::has(x);
    if (!ms.from(x,layout) || !md.from(y,layout)) return false;
    const dnnl_dim_t st[2] = {(dnnl_dim_t)o.stride[0], (dnnl_dim_t)o.stride[1]};
    const dnnl_dim_t ks[2] = {(dnnl_dim_t)kernel[0], (dnnl_dim_t)kernel[1]};
    const dnnl_dim_t di[2] = {0, 0};
    const dnnl_dim_t pl[2] = {(dnnl_dim_t)o.pad[0], (dnnl_dim_t)o.pad[1]};
    const dnnl_dim_t pr[2] = {(dnnl_dim_t)o.pad[0], (dnnl_dim_t)o.pad[1]};
    Pd pd;
    if (dn::pool_pd(&pd.p, eng.p, dnnl_forward_inference,
                    (dnnl_alg_kind_t)(max_pool ? dnnl_pooling_max
                                               : dnnl_pooling_avg_exclude_padding),
                    ms.p, md.p, st, ks, di, pl, pr, nullptr) != dnnl_success) {
        return false;
    }
    return exec(eng.p, stm.p, pd.p, layout?CpuLayout::read(x):x.data<float>(), nullptr,
                layout?CpuLayout::write(y):y.data<float>());
}

// ---- 层归一(末维, affine 权重) ----
bool layer_norm(const Tensor& x, const Tensor& w, const Tensor& b,
                Tensor& y, double eps) {
    if (dn::family_off("norm") || !dn::available_onednn()) return false;
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md ms, mw, mb, md;
    if (!ms.from(x) || !mw.from(w) || !mb.from(b) || !md.from(y)) return false;
    Pd pd;
    if (dn::ln_pd(&pd.p, eng.p, dnnl_forward_inference, ms.p, md.p, nullptr,
                  (float)eps,
                  (unsigned)(dnnl_use_scale | dnnl_use_shift), nullptr) != dnnl_success) {
        return false;
    }
    Prim prim;
    if (dn::primitive_create(&prim.p, pd.p) != dnnl_success) return false;
    const_dnnl_memory_desc_t sp_md =
        dn::pd_query_md(pd.p, dnnl_query_scratchpad_md, 0);
    Mem m0, m1, m2, m3, msp;
    if (!m0.wrap(dn::pd_query_md(pd.p, dnnl_query_exec_arg_md, DNNL_ARG_SRC), eng.p, x.data<float>())) return false;
    if (!m1.wrap(dn::pd_query_md(pd.p, dnnl_query_exec_arg_md, DNNL_ARG_DST), eng.p, y.data<float>())) return false;
    if (!m2.wrap(dn::pd_query_md(pd.p, dnnl_query_exec_arg_md, DNNL_ARG_SCALE), eng.p, w.data<float>())) return false;
    if (!m3.wrap(dn::pd_query_md(pd.p, dnnl_query_exec_arg_md, DNNL_ARG_SHIFT), eng.p, b.data<float>())) return false;
    if (sp_md && !msp.wrap(sp_md, eng.p, DNNL_MEMORY_ALLOCATE)) return false;
    dnnl_exec_arg_t args[5] = {{DNNL_ARG_SRC, m0.p}, {DNNL_ARG_DST, m1.p},
                               {DNNL_ARG_SCALE, m2.p}, {DNNL_ARG_SHIFT, m3.p},
                               {DNNL_ARG_SCRATCHPAD, msp.p}};
    const int n = sp_md ? 5 : 4;
    if (dn::execute(prim.p, stm.p, n, args) != dnnl_success) return false;
    return dn::stream_wait(stm.p) == dnnl_success;
}

// ---- 批归一(推理语义: 用给定统计量) ----
bool batch_norm(const Tensor& x, const Tensor& w, const Tensor& b,
                const Tensor& mean, const Tensor& var, Tensor& y, double eps) {
    if (dn::family_off("norm") || !dn::available_onednn()) return false;
    Eng eng;
    Stm stm;
    if (!eng.ok() || !stm.ok()) return false;
    Md ms, md;
    if (!ms.from(x) || !md.from(y)) return false;
    Pd pd;
    if (dn::bn_pd(&pd.p, eng.p, dnnl_forward_inference, ms.p, md.p, (float)eps,
                  (unsigned)(dnnl_use_global_stats | dnnl_use_scale | dnnl_use_shift),
                  nullptr) != dnnl_success) {
        return false;
    }
    Prim prim;
    if (dn::primitive_create(&prim.p, pd.p) != dnnl_success) return false;
    const_dnnl_memory_desc_t sp_md =
        dn::pd_query_md(pd.p, dnnl_query_scratchpad_md, 0);
    Mem m0, m1, m2, m3, m4, m5, msp;
    auto q = [&](Mem& m, int arg, const void* p) {
        return m.wrap(dn::pd_query_md(pd.p, dnnl_query_exec_arg_md, arg), eng.p,
                      const_cast<void*>(p));
    };
    if (!q(m0, DNNL_ARG_SRC, x.data<float>())) return false;
    if (!q(m1, DNNL_ARG_DST, y.data<float>())) return false;
    if (!q(m2, DNNL_ARG_SCALE, w.data<float>())) return false;
    if (!q(m3, DNNL_ARG_SHIFT, b.data<float>())) return false;
    if (!q(m4, DNNL_ARG_MEAN, mean.data<float>())) return false;
    if (!q(m5, DNNL_ARG_VARIANCE, var.data<float>())) return false;
    if (sp_md && !msp.wrap(sp_md, eng.p, DNNL_MEMORY_ALLOCATE)) return false;
    dnnl_exec_arg_t args[7] = {{DNNL_ARG_SRC, m0.p}, {DNNL_ARG_DST, m1.p},
                               {DNNL_ARG_SCALE, m2.p}, {DNNL_ARG_SHIFT, m3.p},
                               {DNNL_ARG_MEAN, m4.p}, {DNNL_ARG_VARIANCE, m5.p},
                               {DNNL_ARG_SCRATCHPAD, msp.p}};
    const int n = sp_md ? 7 : 6;
    if (dn::execute(prim.p, stm.p, n, args) != dnnl_success) return false;
    return dn::stream_wait(stm.p) == dnnl_success;
}

} // namespace onednn
} // namespace znn
