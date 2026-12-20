#include "cpu_layout.hpp"
#include "cpu_memory.hpp"
#include "cpu_parallel.hpp"
#include "dynlib.hpp"
#include <cstring>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>

namespace znn {
namespace { std::atomic<size_t> materialized{0}; }
size_t CpuLayout::materializations() { return materialized.load(); }
CpuLayout::Guard::Guard(Span<const Tensor*> inputs) {
    bool packed=false;for(size_t i=0;i<inputs.size();++i)packed=packed||CpuLayout::has(*inputs[i]);
    if(!packed)return;
    std::vector<Storage*> storage;
    for(size_t i=0;i<inputs.size();++i)if(inputs[i]->device()==Device::CPU)
        storage.push_back(inputs[i]->impl_->storage);
    std::sort(storage.begin(),storage.end(),std::less<Storage*>{});
    storage.erase(std::unique(storage.begin(),storage.end()),storage.end());
    locks.reserve(storage.size());for(auto* s:storage)locks.emplace_back(s->layout_mutex_);
}
void* Storage::data() const {
    if(!nhwc_.load(std::memory_order_acquire))return data_;
    std::lock_guard<std::recursive_mutex> lock(layout_mutex_);
    if(nhwc_.load(std::memory_order_relaxed)) {
        const auto& s=layout_shape_;
        const int64_t C=s[1],S=s[2]*s[3],N=s[0];
        float* dst=static_cast<float*>(cpu_acquire(bytes_));
        const float* src=static_cast<float*>(data_);
        #pragma omp parallel for if(N*C*S>4096)
        for(int64_t nc=0;nc<N*C;++nc)for(int64_t i=0;i<S;++i)
            dst[nc*S+i]=src[((nc/C)*S+i)*C+nc%C];
        cpu_release(data_,bytes_);
        const_cast<Storage*>(this)->data_=dst;
        nhwc_.store(false,std::memory_order_release);
        ++materialized;
    }
    return data_;
}
bool CpuLayout::enabled() {
    return !Runtime::grad_enabled() && !dynlib::onednn::family_off("activation_layout")
        && dynlib::onednn::available_onednn();
}
bool CpuLayout::has(const Tensor& t) {
    return t.impl_ && t.impl_->device==Device::CPU && t.impl_->storage
        && t.impl_->storage->nhwc_.load(std::memory_order_acquire);
}
float* CpuLayout::read(const Tensor& t) {
    return has(t)?static_cast<float*>(t.impl_->storage->data_):t.data<float>();
}
float* CpuLayout::write(Tensor& t) {
    auto* s=t.impl_->storage;
    s->layout_shape_=t.shape();s->nhwc_.store(true,std::memory_order_release);
    return static_cast<float*>(s->data_);
}
// NHWC depthwise avoids im2col and a separate tiny GEMM for each channel.
// Keep only 32 accumulators per worker; no full-image temporary is retained.
bool CpuLayout::depthwise(const Tensor& x,const Tensor& w,Tensor& y,const Conv2dOptions& o) {
#if !defined(__aarch64__) && !defined(_M_ARM64)
    // x86 oneDNN has specialized JIT depthwise kernels; keep them by default.
    if(!std::getenv("ZNN_CPU_DEPTHWISE_NATIVE"))return false;
#endif
    if(!enabled() || !has(x) || x.dtype()!=DType::F32 || w.dtype()!=DType::F32
       || x.dim_count()!=4 || w.dim_count()!=4 || !w.is_contiguous()
       || o.groups!=x.size(1) || w.size(0)!=x.size(1) || w.size(1)!=1
       || std::getenv("ZNN_CPU_DEPTHWISE_OFF"))return false;
    const int64_t N=x.size(0),C=x.size(1),H=x.size(2),W=x.size(3);
    const int64_t HO=y.size(2),WO=y.size(3),KH=w.size(2),KW=w.size(3),blocks=(C+31)/32;
    if(C==0 || HO==0 || WO==0)return false;
    // Measured ARM crossover: small maps and a single worker favour vendor GEMM.
    // Explicit native mode is retained for same-version A/B and boundary tests.
    if(!std::getenv("ZNN_CPU_DEPTHWISE_NATIVE") &&
       (HO*WO<16384 || cpu_workers(N*HO*WO*C*KH*KW,N*HO*WO*blocks)<2))return false;
    // Materialize weights before obtaining activation pointers (aliases allowed).
    const float* wp=w.data<float>();
    if(!has(x))return false;
    std::vector<float> weights(size_t(KH*KW*C));
    for(int64_t k=0;k<KH*KW;++k)for(int64_t c=0;c<C;++c)weights[k*C+c]=wp[c*KH*KW+k];
    const float* xp=read(x);float* yp=write(y);
    const char* tileMode=std::getenv("ZNN_CPU_DEPTHWISE_TILE");
    if(tileMode && std::strcmp(tileMode,"0")!=0) {
        // Four adjacent outputs reuse each weight packet. Fixed width avoids
        // dynamic Eigen head() expressions in the innermost kernel loop.
        const int64_t cb=(C+7)/8,wb=(WO+3)/4,tasks=N*HO*wb*cb;
        const int threads=cpu_workers(N*HO*WO*C*KH*KW,tasks);
        #pragma omp parallel for num_threads(threads) if(threads>1)
        for(int64_t t=0;t<tasks;++t) {
            const int64_t c=(t%cb)*8,q=t/cb,ow=(q%wb)*4,oh=(q/wb)%HO,n=q/(wb*HO);
            const int count=int(std::min<int64_t>(8,C-c)),pixels=int(std::min<int64_t>(4,WO-ow));
            Eigen::Array<float,8,1> acc[4];for(auto& v:acc)v.setZero();
            for(int64_t kh=0;kh<KH;++kh) {
                const int64_t ih=oh*o.stride[0]-o.pad[0]+kh*o.dilation[0];
                if(ih<0 || ih>=H)continue;
                for(int64_t kw=0;kw<KW;++kw) {
                    const float* weight=weights.data()+(kh*KW+kw)*C+c;
                    Eigen::Array<float,8,1> wv=Eigen::Array<float,8,1>::Zero();
                    if(count==8)wv=Eigen::Map<const Eigen::Array<float,8,1>>(weight);
                    else for(int j=0;j<count;++j)wv[j]=weight[j];
                    for(int i=0;i<pixels;++i) {
                        const int64_t iw=(ow+i)*o.stride[1]-o.pad[1]+kw*o.dilation[1];
                        if(iw<0 || iw>=W)continue;
                        const float* input=xp+((n*H+ih)*W+iw)*C+c;
                        if(count==8)acc[i]+=Eigen::Map<const Eigen::Array<float,8,1>>(input)*wv;
                        else for(int j=0;j<count;++j)acc[i][j]+=input[j]*wv[j];
                    }
                }
            }
            for(int i=0;i<pixels;++i) {
                float* output=yp+((n*HO+oh)*WO+ow+i)*C+c;
                if(count==8) {Eigen::Map<Eigen::Array<float,8,1>> dst(output);dst=acc[i];}
                else for(int j=0;j<count;++j)output[j]=acc[i][j];
            }
        }
        return true;
    }
    const int64_t tasks=N*HO*WO*blocks;
    const int threads=cpu_workers(N*HO*WO*C*KH*KW,tasks);
    #pragma omp parallel for num_threads(threads) if(threads>1)
    for(int64_t t=0;t<tasks;++t) {
        const int64_t c=(t%blocks)*32,p=t/blocks,ow=p%WO,oh=(p/WO)%HO,n=p/(WO*HO);
        const int count=int(std::min<int64_t>(32,C-c));
        Eigen::Array<float,32,1> acc=Eigen::Array<float,32,1>::Zero();
        for(int64_t kh=0;kh<KH;++kh) {
            const int64_t ih=oh*o.stride[0]-o.pad[0]+kh*o.dilation[0];
            if(ih<0 || ih>=H)continue;
            for(int64_t kw=0;kw<KW;++kw) {
                const int64_t iw=ow*o.stride[1]-o.pad[1]+kw*o.dilation[1];
                if(iw<0 || iw>=W)continue;
                acc.head(count)+=Eigen::Map<const Eigen::ArrayXf>(xp+((n*H+ih)*W+iw)*C+c,count)
                    *Eigen::Map<const Eigen::ArrayXf>(weights.data()+(kh*KW+kw)*C+c,count);
            }
        }
        Eigen::Map<Eigen::ArrayXf>(yp+p*C+c,count)=acc.head(count);
    }
    return true;
}
bool CpuLayout::propagate(const char* op,Span<const Tensor*> in,Tensor& y,const void* options) {
    if(y.device()!=Device::CPU || y.dtype()!=DType::F32 || y.dim_count()!=4 || !enabled())return false;
    const Tensor& x=*in[0];
    if(!has(x))return false;
    const int64_t C=y.size(1),S=y.size(2)*y.size(3),N=y.size(0);
    if((!std::strcmp(op,"add") || !std::strcmp(op,"mul")) && in.size()==2) {
        const Tensor& b=*in[1];
        const bool same=b.shape()==y.shape();
        const bool channel=b.dim_count()==4 && b.size(0)==1 && b.size(1)==C && b.size(2)==1 && b.size(3)==1;
        if(!(x.shape()==y.shape()) || !(same||channel||b.numel()==1) || !b.is_contiguous())return false;
        const bool packed=has(b),mul=!std::strcmp(op,"mul");
        const float* xp=read(x);const float* bp=read(b);float* yp=write(y);
        // Vectorize NHWC channel/scalar broadcasts without per-element index branches.
        if(channel || b.numel()==1 || (same && packed)) {
            // 小通道/标量广播: 行内标量内层循环。C=3 时逐行 Eigen 窄映射的
            // 构造开销淹没 SIMD(1024² 实测 55ms), 标量循环反而贴内存带宽。
            if(C<=8 || b.numel()==1) {
                const float bv=bp[0];
                #pragma omp parallel for if(N*C*S>4096)
                for(int64_t i=0;i<N*S;++i) {
                    const float* xr=xp+i*C;float* yr=yp+i*C;
                    if(b.numel()==1) {
                        if(mul)for(int64_t c=0;c<C;++c)yr[c]=xr[c]*bv;
                        else   for(int64_t c=0;c<C;++c)yr[c]=xr[c]+bv;
                    } else {
                        const float* br=bp+(channel?0:i*C);
                        if(mul)for(int64_t c=0;c<C;++c)yr[c]=xr[c]*br[c];
                        else   for(int64_t c=0;c<C;++c)yr[c]=xr[c]+br[c];
                    }
                }
            } else {
                #pragma omp parallel for if(N*C*S>4096)
                for(int64_t i=0;i<N*S;++i) {
                    Eigen::Map<const Eigen::ArrayXf> src(xp+i*C,C);
                    Eigen::Map<Eigen::ArrayXf> dst(yp+i*C,C);
                    if(b.numel()==1) {if(mul)dst=src*bp[0];else dst=src+bp[0];}
                    else {
                        Eigen::Map<const Eigen::ArrayXf> rhs(bp+(channel?0:i*C),C);
                        if(mul)dst=src*rhs;else dst=src+rhs;
                    }
                }
            }
        } else {
            #pragma omp parallel for if(N*C*S>4096)
            for(int64_t i=0;i<N*S;++i)for(int64_t c=0;c<C;++c) {
                const int64_t j=((i/S)*C+c)*S+i%S;
                yp[i*C+c]=mul?xp[i*C+c]*bp[j]:xp[i*C+c]+bp[j];
            }
        }
        return true;
    }
    if(!std::strcmp(op,"prelu") && in.size()==2) {
        // NHWC 末维=通道, slope(C,) 按位置对齐 —— Eigen select 向量化免索引分支
        const Tensor& s=*in[1];
        if(s.numel()!=C || !s.is_contiguous())return false;
        const float* xp=read(x);const float* sp=s.data<float>();float* yp=write(y);
        Eigen::Map<const Eigen::ArrayXf> sv(sp, C);
        #pragma omp parallel for if(N*C*S>4096)
        for(int64_t i=0;i<N*S;++i) {
            Eigen::Map<const Eigen::ArrayXf> src(xp+i*C,C);
            Eigen::Map<Eigen::ArrayXf> dst(yp+i*C,C);
            dst=(src>0.f).select(src,sv*src);
        }
        return true;
    }
    if(!std::strcmp(op,"upsample2x")) {
        const float* xp=read(x);float* yp=write(y);const int64_t H=y.size(2),W=y.size(3);
        #pragma omp parallel for if(N*C*S>4096)
        for(int64_t i=0;i<N*H;++i)for(int64_t w=0;w<W;++w)
            std::memcpy(yp+(i*W+w)*C,xp+(((i/H)*(H/2)+(i%H)/2)*(W/2)+w/2)*C,C*sizeof(float));
        return true;
    }
    if(!std::strcmp(op,"cat") && *static_cast<const int64_t*>(options)==1) {
        for(size_t j=0;j<in.size();++j)if(!has(*in[j]))return false;
        std::vector<const float*> ptrs;for(size_t j=0;j<in.size();++j)ptrs.push_back(read(*in[j]));
        float* yp=write(y);
        #pragma omp parallel for if(N*C*S>4096)
        for(int64_t i=0;i<N*S;++i) {
            int64_t offset=0;
            for(size_t j=0;j<in.size();++j){auto c=in[j]->size(1);std::memcpy(yp+i*C+offset,ptrs[j]+i*c,c*sizeof(float));offset+=c;}
        }
        return true;
    }
    return false;
}
}
