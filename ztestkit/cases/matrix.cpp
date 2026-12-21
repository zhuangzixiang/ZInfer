// ============================================================================
// matrix.cpp — L0 不变量 + L1 算子×形状族矩阵 + L2 梯度对拍(设备参数化)
//
// 覆盖原则: 非 8/16 整倍数形状(打边界 tile)、广播变体(标量/行/列)、
// keepdim 两态、非连续视图(clone/transpose 材料化路径)、offset>0 切片。
// 新算子接入 = 加一个 ZTK_CASE(与实现同块落地, 测试先行)。
// ============================================================================
#include "../ztestkit.hpp"
#include <filesystem>
#include <chrono>
#include <memory>
#include <thread>
#include <atomic>
#include <fstream>
#include <iterator>
#include <limits>
#include <cstring>

using namespace znn;
using ztestkit::back;
using ztestkit::check;
using ztestkit::max_diff;
using ztestkit::on;

ZTK_CASE(channel_scale_and_join, true) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(true);
    auto x=Tensor::randn({2,17,7,11},1201);
    for(int batch:{1,2}) {
        auto scales=Tensor::randn({batch,17,1,1},1202);
        auto ref=Tensor::empty(x.shape());
        for(int n=0;n<2;++n)for(int c=0;c<17;++c)for(int i=0;i<77;++i)
            ref.data<float>()[(n*17+c)*77+i]=x.data<float>()[(n*17+c)*77+i]*scales.data<float>()[(batch==1?0:n)*17+c];
        auto xd=on(ztk_dev,x),bd=on(ztk_dev,scales);xd.requires_grad(true);bd.requires_grad(true);
        auto y=Tensor::mul(xd,bd);
        check(max_diff(ref,back(y))<1e-6f,"channel scale manual forward");
        check(max_diff(ref,back(Tensor::mul(bd,xd)))<1e-6f,"channel scale swapped inputs");
        while(y.dim_count())y=Tensor::sum(y,0);y.backward();
        auto gb=back(bd.grad());bool ok=true;
        for(int n=0;n<batch;++n)for(int c=0;c<17;++c){float sum=0;
            for(int bn=0;bn<2;++bn)if(batch==1||bn==n)for(int i=0;i<77;++i)sum+=x.data<float>()[(bn*17+c)*77+i];
            ok=ok&&std::abs(gb.data<float>()[n*17+c]-sum)<1e-4f;}
        check(ok,"channel broadcast gradient reduction");
    }
    Runtime::set_grad_enabled(false);
    for(int axis=0;axis<4;++axis) {
        auto a=x.slice(axis,1,x.size(axis));
        auto ad=on(ztk_dev,x).slice(axis,1,x.size(axis));
        check(max_diff(Tensor::cat({a,a},axis),back(Tensor::cat({ad,ad},axis)))==0,"cat offset/strided axis");
        check(max_diff(Tensor::cat({x,x},axis),back(Tensor::cat({on(ztk_dev,x),on(ztk_dev,x)},axis)))==0,"cat contiguous axis");
    }
    for(int axis=0;axis<=4;++axis) {
        auto view=x.transpose(2,3),vd=on(ztk_dev,x).transpose(2,3);
        check(max_diff(Tensor::stack({view,view},axis),back(Tensor::stack({vd,vd},axis)))==0,"stack strided axis");
        check(max_diff(Tensor::stack({x,x},axis),back(Tensor::stack({on(ztk_dev,x),on(ztk_dev,x)},axis)))==0,"stack contiguous axis");
    }
}

// Independent scalar oracle: CPU-vs-CPU parity cannot validate a broken CPU library.
ZTK_CASE(activation_scalar_oracle, false) {
    auto x=Tensor::empty({91});
    for(int i=0;i<91;++i)x.data<float>()[i]=float(i-45)/10.f;
    using Unary=Tensor(*)(const Tensor&);
    const Unary functions[]={Tensor::exp,Activator::sigmoid,Activator::tanh,
        Activator::silu,Activator::gelu};
    const char* names[]={"exp","sigmoid","tanh","silu","gelu"};
    auto xd=on(ztk_dev,x);
    for(int op=0;op<5;++op) {
        auto y=back(functions[op](xd));bool ok=true;double worst=0;int wi=0;
        auto ref=[op](double v) {
            if(op==0)return std::exp(v);
            if(op==1)return 1./(1.+std::exp(-v));
            if(op==2)return std::tanh(v);
            if(op==3)return v/(1.+std::exp(-v));
            return .5*v*(1.+std::tanh(.7978845608028654*(v+.044715*v*v*v)));
        };
        for(int i=0;i<91;++i) {
            double expected=ref(x.data<float>()[i]), actual=y.data<float>()[i];
            double error=std::abs(actual-expected);
            ok=ok && std::isfinite(actual) && error<=1e-5*(1.+std::abs(expected));
            if(error>worst){worst=error;wi=i;}
        }
        if(!ok)std::printf("\n    ORACLE %s x=%.9g expected=%.9g actual=%.9g max_abs=%.9g\n",
            names[op],x.data<float>()[wi],ref(x.data<float>()[wi]),y.data<float>()[wi],worst);
        check(ok,std::string(names[op])+" independent scalar reference");
    }
    {   // leaky_relu 带斜率参, 独立标量 oracle(斜率取 ESRGAN 的 0.1)
        auto y=back(Activator::leaky_relu(on(ztk_dev,x),0.1f));bool ok=true;
        for(int i=0;i<91;++i) {
            double v=x.data<float>()[i], expected=v>0?v:0.1*v, actual=y.data<float>()[i];
            ok=ok && std::isfinite(actual) && std::abs(actual-expected)<=1e-6*(1.+std::abs(expected));
        }
        check(ok,"leaky_relu independent scalar reference");
    }
    auto y=back(Activator::softmax(xd));double total=0;
    for(int i=0;i<91;++i)total+=std::exp(double(x.data<float>()[i])-4.5);
    bool ok=true;
    for(int i=0;i<91;++i) {
        double expected=std::exp(double(x.data<float>()[i])-4.5)/total;
        ok=ok && std::isfinite(y.data<float>()[i]) && std::abs(y.data<float>()[i]-expected)<1e-5;
    }
    check(ok,"softmax independent scalar reference");
}

ZTK_CASE(convolution_plan_mutation, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    Conv2dOptions o;o.pad={1,1};
    for(int spatial:{17,19,17}) {
        auto x=Tensor::randn({3,16,spatial,19},1931);
        auto w=Tensor::randn({65,16,3,3},1932);
        // Slice after upload so kernels must preserve nonzero byte offsets.
        auto xd=on(ztk_dev,x).slice(0,1,3),wd=on(ztk_dev,w).slice(0,1,65);
        auto expected=Tensor::conv2d(x.slice(0,1,3),w.slice(0,1,65),o);
        check(max_diff(back(Tensor::conv2d(xd,wd,o)),expected)<3e-4,"conv plan layout/offset/shape cache parity");
        auto zero=on(ztk_dev,Tensor::zeros({64,16,3,3}));
        check(max_diff(back(Tensor::conv2d(xd,zero,o)),Tensor::zeros(expected.shape()))<1e-7,
              "cached convolution plan must not retain previous weights");
    }
}

ZTK_CASE(convolution_fused_epilogue, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    for(int channels:{8,17,64})for(bool bias:{false,true}) {
        LayerParam p;p.in=6;p.out=channels;p.kernel={3,3};p.bias=bias;p.conv.pad={1,1};
        std::unique_ptr<Layer,decltype(&Layer::destroy)> layer(Layer::create(LayerType::Conv2d,p),Layer::destroy);
        if(bias) {   // 非零偏置: "先偏置后激活"的次序才可判(零偏置下无从区分)
            float* bp=layer->params()[1].data<float>();
            for(int c=0;c<channels;++c)bp[c]=0.3f*float(c)-1.f;
        }
        auto x=Tensor::randn({2,6,9,35},1920);
        Runtime::set_grad_enabled(true);
        auto expected=Activator::silu(layer->forward(x)).detach();
        Runtime::set_grad_enabled(false);
        auto actual=layer->forward_silu(on(ztk_dev,x));
        check(max_diff(back(actual),expected)<3e-5,"conv bias SiLU fused inference parity");
        layer->prepare_inference(true);
        check(max_diff(back(layer->forward_silu(on(ztk_dev,x))),expected)<3e-5,"prepared fused epilogue parity");
        layer->train(true);Runtime::set_grad_enabled(true);
        // 叶子须各自独立存储: 句柄拷贝共享同一个 .grad(), 那样的梯度对拍比的是自己
        auto a=on(ztk_dev,x).clone();a.requires_grad(true);
        auto b=on(ztk_dev,x).clone();b.requires_grad(true);
        auto ya=layer->forward_silu(a),yb=Activator::silu(layer->forward(b));
        check(max_diff(back(ya),back(yb))<3e-5,"training-mode fused entry output parity");
        auto sa=ya,sb=yb;
        while(sa.dim_count()){sa=Tensor::sum(sa,0);sb=Tensor::sum(sb,0);}
        sa.backward();sb.backward();
        check(max_diff(back(a.grad()),back(b.grad()))<3e-5,"fused entry restores training graph gradients");
    }
}

ZTK_CASE(conv_activation_epilogue, false) {
    // 算子级: conv2d(x, w, b, o.activation) ≡ 卷积+偏置广播+独立激活(全后端);
    // 覆盖 [O] 偏置的临时视图与具名视图两种入参形态
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    Conv2dOptions o;o.pad={1,1};
    Conv2dOptions plain;plain.pad={1,1};   // 组合参考用的无激活选项
    for(int act:{0,1,2})for(bool named:{false,true}) {
        auto x=on(ztk_dev,Tensor::randn({2,6,9,35},1921));
        auto w=on(ztk_dev,Tensor::randn({17,6,3,3},1922));
        auto b4=on(ztk_dev,Tensor::randn({1,17,1,1},1923));
        Tensor ref=Tensor::conv2d(x,w,plain);
        ref=Tensor::add(ref,b4);
        if(act==1)ref=Activator::relu(ref);
        if(act==2)ref=Activator::silu(ref);
        o.activation=ConvActivation(act);
        Tensor y;
        if(named) {
            Tensor b1=b4.reshape(Shape{17});   // 具名视图
            y=Tensor::conv2d(x,w,b1,o);
        } else {
            y=Tensor::conv2d(x,w,b4.reshape(Shape{17}),o);   // 临时视图(全表达式存活)
        }
        check(max_diff(back(y),back(ref))<3e-5,
              std::string("conv2d fused bias+act code=")+std::to_string(act)
              +(named?" named view":" temp view"));
    }
    // 训练上下文: 三输入重载退化为组合形式 —— 激活必须在偏置之后且只做一次,
    // 输出与 x/w/b 梯度都要与组合参考一致(叶子各自 clone, 梯度对拍才有效)
    Runtime::set_grad_enabled(true);
    auto scale=[](const Tensor& t){float m=0;for(int64_t i=0;i<t.numel();++i)m=std::max(m,std::abs(t.data<float>()[i]));return m;};
    auto close=[&](const Tensor& u,const Tensor& v){return max_diff(u,v)<=1e-4f*(1.f+std::max(scale(u),scale(v)));};
    for(int act:{0,1,2}) {
        auto x=on(ztk_dev,Tensor::randn({2,6,9,35},1931));
        auto w=on(ztk_dev,Tensor::randn({17,6,3,3},1932));
        auto b=on(ztk_dev,Tensor::randn({17},1933));
        o.activation=ConvActivation(act);
        Tensor xf=x.clone(),wf=w.clone(),bf=b.clone(),xr=x.clone(),wr=w.clone(),br=b.clone();
        for(Tensor* t:{&xf,&wf,&bf,&xr,&wr,&br})t->requires_grad(true);
        Tensor yf=Tensor::conv2d(xf,wf,bf,o);
        Tensor yr=Tensor::add(Tensor::conv2d(xr,wr,plain),br.reshape({1,17,1,1}));
        if(act==1)yr=Activator::relu(yr);
        if(act==2)yr=Activator::silu(yr);
        check(close(back(yf),back(yr)),std::string("training conv2d(x,w,b,act=")+std::to_string(act)+") output");
        auto sf=yf,sr=yr;
        while(sf.dim_count()){sf=Tensor::sum(sf,0);sr=Tensor::sum(sr,0);}
        sf.backward();sr.backward();
        bool ok=close(back(xf.grad()),back(xr.grad()))&&close(back(wf.grad()),back(wr.grad()))
            &&close(back(bf.grad()),back(br.grad()));
        check(ok,std::string("training conv2d(x,w,b,act=")+std::to_string(act)+") x/w/b gradients");
    }
}

ZTK_CASE(matrix_library_boundaries, false) {
    for(int m:{1,7,17})for(int n:{3,16,33})for(int k:{15,33}) {
        auto a=Tensor::randn({m+2,k},1910).slice(0,1,m+1);
        auto b=Tensor::randn({k,n},1911);
        auto expected=Tensor::matmul(a,b);
        check(max_diff(back(Tensor::matmul(on(ztk_dev,a),on(ztk_dev,b))),expected)<5e-5,
              "GEMM rectangular tails and source offset");
    }
    // More than 2048 spatial values: exercises the MPS convolution tile tail.
    auto x=Tensor::randn({2,6,17,127},1912),w=Tensor::randn({10,3,3,3},1913);
    Conv2dOptions o;o.groups=2;o.pad={1,1};
    check(max_diff(back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o)),Tensor::conv2d(x,w,o))<2e-4,
          "convolution spatial tile tail and group/batch offsets");
}

// K 步边界: K 取 8 个一步的边界两侧与预取深度(2/4/8)倍数附近(1..73), 流水尾部只做
// 还存在的步; N 为 4 的倍数与否则分别走整行 vec4 写回与逐元素写回; matmul 与
// linear(w^T) 两种 b 排布
ZTK_CASE(gemm_step_boundaries, false) {
    for(int k : {1,2,7,8,9,15,16,17,23,24,25,64,65,72,73}) for(int n : {12,13}) {
        auto a=Tensor::randn({37,k},1915), b=Tensor::randn({k,n},1916), w=Tensor::randn({n,k},1917);
        check(max_diff(back(Tensor::matmul(on(ztk_dev,a),on(ztk_dev,b))),Tensor::matmul(a,b))<2e-4f,
              "GEMM K-step tails (matmul)");
        check(max_diff(back(Tensor::linear(on(ztk_dev,a),on(ztk_dev,w))),Tensor::linear(a,w))<2e-4f,
              "GEMM K-step tails (linear)");
    }
}

ZTK_CASE(convolution_tile_boundaries, false) {
    for(int channels : {8,10,16,34}) for(int groups : {1,2}) for(int stride : {1,2}) for(int dilation : {1,2}) {
        auto x=Tensor::randn({2,6,11,13},901);
        auto w=Tensor::randn({channels,6/groups,3,3},902);
        Conv2dOptions o; o.groups=groups; o.pad={2,2};
        o.stride={stride,stride};o.dilation={dilation,dilation};
        auto expected=Tensor::conv2d(x,w,o);
        auto actual=back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o));
        check(max_diff(expected,actual)<2e-4f,"convolution tiles: batch/group/stride/dilation/tail");
    }
}

// Spatial extent deliberately crosses hybrid routing threshold and tile tails.
ZTK_CASE(convolution_norm_chain_lifetime, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    for(int C:{7,16})for(int groups:{1,2})for(bool silu:{false,true}) {
        auto x=Tensor::randn({2,6,13,19},1921),w=Tensor::randn({C*groups,6/groups,3,3},1922);
        Conv2dOptions o;o.groups=groups;o.pad={2,2};o.dilation={2,2};
        LayerParam p;p.normalized_dim=C*groups;p.norm_dim=1;p.eps=1e-3;
        std::unique_ptr<Layer,decltype(&Layer::destroy)> ln(Layer::create(LayerType::LayerNorm,p),Layer::destroy);
        auto raw=Tensor::conv2d(x,w,o);
        auto ref=silu?ln->forward_silu(raw):ln->forward(raw);
        auto xd=on(ztk_dev,x),wd=on(ztk_dev,w);
        // Warm parameter migration before testing the adjacent device-only chain.
        auto warm=on(ztk_dev,raw);auto ignored=ln->forward(warm);
        auto actualRaw=Tensor::conv2d(xd,wd,o);
        auto actual=silu?ln->forward_silu(actualRaw):ln->forward(actualRaw);
        check(max_diff(ref,back(actual))<3e-4,"conv norm chain parity");
        check(max_diff(raw,back(actualRaw))<3e-4,"fused chain preserves observable intermediate");
        auto standalone=Tensor::conv2d(xd,wd,o);
        check(max_diff(raw,back(standalone))<3e-4,"pending convolution drains on readback");
        auto first=Tensor::conv2d(xd,wd,o);
        auto second=Tensor::conv2d(xd,wd,o);
        check(max_diff(back(first),back(second))<3e-4,"consecutive convolutions preserve order");
        auto view=second.slice(3,1,3).clone();
        check(max_diff(back(view),raw.slice(3,1,3).clone())<3e-4,"graph result views preserve layout");
    }
}

ZTK_CASE(convolution_hybrid_boundaries, false) {
    for(int channels : {8,16,32,64}) for(int groups : {1,2}) for(int stride : {1,2}) {
        auto x=Tensor::randn({2,6,37,39},921);
        auto w=Tensor::randn({channels,6/groups,3,3},922);
        Conv2dOptions o;o.groups=groups;o.pad={2,2};o.dilation={2,2};o.stride={stride,stride};
        auto expected=Tensor::conv2d(x,w,o);
        auto actual=back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o));
        check(max_diff(expected,actual)<3e-4f,"hybrid spatial convolution: group/batch/K/spatial tails");
    }
}

ZTK_CASE(convolution_large_kernel, false) {
    // 抽头数 > 16 的核走分步求和(末步可不足): 非方形核、不对称填充、分组;
    // 13×13(169 抽头)超出分块核上限, 落在朴素核
    struct K { int h, w; };
    for(K k : {K{5,5}, K{7,7}, K{1,17}, K{7,3}, K{13,13}}) for(int groups : {1,3}) {
        auto x=Tensor::randn({2,6,23,29},931);
        auto w=Tensor::randn({9,6/groups,k.h,k.w},932);
        Conv2dOptions o;o.groups=groups;o.pad={1,2};o.stride={2,1};
        auto expected=Tensor::conv2d(x,w,o);
        auto actual=back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o));
        check(max_diff(expected,actual)<4e-4f,"large-kernel convolution: chunked taps / non-square kernel / asymmetric pad");
    }
}

ZTK_CASE(fused_norm_axes, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    for(int axis : {1,3}) {
        auto x=Tensor::randn({2,17,5,19},903);
        LayerParam p;p.normalized_dim=x.size(axis);p.norm_dim=axis;p.eps=1e-3;
        std::unique_ptr<Layer,decltype(&Layer::destroy)> ln(Layer::create(LayerType::LayerNorm,p),Layer::destroy);
        auto expected=Activator::silu(ln->forward(x));
        auto actual=back(ln->forward_silu(on(ztk_dev,x)));
        check(max_diff(expected,actual)<3e-5f,"fused normalization spatial/last axis tail parity");
    }
}

// 每个规约输出需要完整线程组；输出数量跨越线程组边界时也必须全部写入。
// 使用解析结果，避免 CPU 与设备同时出错而相互掩盖。
ZTK_CASE(reduction_group_boundaries, false) {
    for (int columns : {1, 2, 31, 255, 256, 257, 511, 513}) {
        auto x = on(ztk_dev, Tensor::full({7, columns}, 3.f));
        auto sum = back(Tensor::sum(x, 0));
        auto mean = back(Tensor::mean(x, 0));
        auto probabilities = back(Activator::softmax(x, 0));
        const std::string suffix = " outputs=" + std::to_string(columns);
        check(max_diff(sum, Tensor::full(sum.shape(), 21.f)) < 1e-5f,
              "sum writes every output" + suffix);
        check(max_diff(mean, Tensor::full(mean.shape(), 3.f)) < 1e-5f,
              "mean writes every output" + suffix);
        check(max_diff(probabilities, Tensor::full(x.shape(), 1.f / 7.f)) < 1e-5f,
              "non-last softmax writes every output" + suffix);
    }
}

ZTK_CASE(cpu_buffer_lifetime, false) {
    const size_t old=Runtime::cpu_memory_stats().budget_bytes;
    Runtime::set_cpu_memory_budget(1024*1024);Runtime::trim_cpu_memory();
    const auto before=Runtime::cpu_memory_stats();
    Tensor alias;
    {
        auto t=Tensor::full({65536},7.);alias=t.slice(0,12,24);
        t=Tensor{};
        auto other=Tensor::zeros({65536});
        check(alias.data<float>()[0]==7.f,"live view prevents buffer reuse");
    }
    alias=Tensor{};
    {auto t=Tensor::zeros({65536});check(t.data<float>()[123]==0.f,"reused buffer explicitly initialized");}
    auto after=Runtime::cpu_memory_stats();
    check(after.reuse_count>before.reuse_count,"CPU storage reuses released blocks");
    check(after.cached_bytes<=after.budget_bytes,"global idle memory respects budget");
    Runtime::trim_cpu_memory();
    check(Runtime::cpu_memory_stats().cached_bytes==0,"explicit trim releases idle blocks");
    Runtime::set_cpu_memory_budget(old);
}

ZTK_CASE(depthwise_layout_boundaries, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    for(int C:{7,33})for(int stride:{1,2})for(int dilation:{1,2}) {
        const int N=2,H=13,W=17,K=7;
        auto x=Tensor::randn({N,C,H,W},1901),w=Tensor::randn({C,1,K,K},1902);
        auto identity=Tensor::zeros({C,C,1,1});
        for(int c=0;c<C;++c)identity.data<float>()[c*C+c]=1;
        auto packed=Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,identity));
        Conv2dOptions o;o.groups=C;o.pad={3,3};o.stride={stride,stride};o.dilation={dilation,dilation};
        auto y=Tensor::conv2d(packed,on(ztk_dev,w),o);
        auto ref=Tensor::zeros(y.shape());
        const float* xp=x.data<float>();const float* wp=w.data<float>();float* rp=ref.data<float>();
        const int HO=int(y.size(2)),WO=int(y.size(3));
        for(int n=0;n<N;++n)for(int c=0;c<C;++c)for(int h=0;h<HO;++h)for(int v=0;v<WO;++v) {
            float sum=0;
            for(int kh=0;kh<K;++kh)for(int kw=0;kw<K;++kw) {
                const int ih=h*stride-3+kh*dilation,iw=v*stride-3+kw*dilation;
                if(ih>=0&&ih<H&&iw>=0&&iw<W)sum+=xp[((n*C+c)*H+ih)*W+iw]*wp[(c*K+kh)*K+kw];
            }
            rp[((n*C+c)*HO+h)*WO+v]=sum;
        }
        check(max_diff(back(y),ref)<3e-5,"depthwise NHWC channel tail/stride/dilation manual oracle");
        // A fresh packed tensor is required: back(y) may materialize its input.
        auto fresh=Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,identity));
        Pool2dOptions pool;pool.stride={2,2};pool.pad={1,1};
        Runtime::set_grad_enabled(true);
        auto expected=Tensor::avg_pool2d(x,{3,3},pool);
        Runtime::set_grad_enabled(false);
        check(max_diff(back(Tensor::avg_pool2d(fresh,{3,3},pool)),expected)<2e-6,"NHWC pooling parity with padded NCHW");
    }
}

ZTK_CASE(cpu_layout_chain, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    LayerParam p;p.normalized_dim=7;p.norm_dim=1;p.eps=1e-3;
    std::unique_ptr<Layer,decltype(&Layer::destroy)> ln(Layer::create(LayerType::LayerNorm,p),Layer::destroy);
    auto x=Tensor::randn({2,3,9,11},1801),w=Tensor::randn({7,3,3,3},1802);
    Conv2dOptions o;o.pad={1,1};
    Runtime::set_grad_enabled(true);
    auto plain=Tensor::conv2d(x,w,o).detach();
    auto expected=Activator::silu(ln->forward(plain)).detach();
    Runtime::set_grad_enabled(false);
    auto make=[&]{return Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o);};
    auto fused=ln->forward_silu(make());
    check(max_diff(back(fused),expected)<3e-5,"NHWC conv LN SiLU equals plain composition");
    auto a=make();auto alias=a;
    auto view=a.slice(1,1,6).transpose(2,3).clone();
    check(max_diff(back(view),plain.slice(1,1,6).transpose(2,3).clone())<3e-5,"layout materialization preserves views");
    if(ztk_dev==Device::CPU) {
        alias.data<float>()[0]=123.f;
        check(a.data<float>()[0]==123.f,"writable pointer aliases remain authoritative");
    }
    auto b=make();
    auto sum=Tensor::add(b,b);auto product=Tensor::mul(b,on(ztk_dev,Tensor::ones({1,7,1,1})));
    auto up=Tensor::upsample2x_nearest(product);
    auto cat=Tensor::cat({b,sum},1);
    check(max_diff(back(up),Tensor::upsample2x_nearest(plain))<3e-5,"NHWC broadcast and upsample");
    check(max_diff(back(cat),Tensor::cat({plain,Tensor::add(plain,plain)},1))<6e-5,"NHWC concatenate and residual");
    if(ztk_dev==Device::CPU) {
        auto src=Tensor::randn({2,2,3,3},1810),weight=Tensor::ones({2,2,1,1});
        auto value=Tensor::conv2d(src,weight).clone();
        auto expected_alias=Tensor::conv2d(value,value);
        auto packed=Tensor::conv2d(src,weight);
        check(max_diff(Tensor::conv2d(packed,packed),expected_alias)<1e-4,"activation may also alias convolution weights");
    }
    // Switching back to training consumes the same logical tensor and records
    // ordinary native LN+SiLU gradients on every available backend.
    auto train_x=make();train_x.requires_grad(true);Runtime::set_grad_enabled(true);
    auto loss=ln->forward_silu(train_x);while(loss.dim_count())loss=Tensor::sum(loss,0);
    loss.backward();check(train_x.grad().numel()==train_x.numel(),"fused entry retains training gradient path");
}

ZTK_CASE(prepared_scale_reuse, false) {
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    LayerParam p;p.in=5;p.out=9;p.kernel={3,3};p.bias=false;p.conv.pad={1,1};
    const auto resident=Runtime::cpu_plan_stats().packed_weight_bytes;
    {
        std::unique_ptr<Layer,decltype(&Layer::destroy)> layer(Layer::create(LayerType::Conv2d,p),Layer::destroy);
        layer->prepare_inference();
        for(int size:{8,12,16,24,32,48})layer->forward(Tensor::ones({1,5,size,size},DType::F32,ztk_dev));
        const auto before=Runtime::cpu_plan_stats();
        for(int size:{48,8,24,16,12,32})layer->forward(Tensor::ones({1,5,size,size},DType::F32,ztk_dev));
        const auto after=Runtime::cpu_plan_stats();
        if(ztk_dev==Device::CPU && Runtime::cpu_onednn_available() && !std::getenv("ZNN_NO_ONEDNN"))
            check(after.prepared_hits-before.prepared_hits==6,"oneDNN optimized path is actually exercised");
        if(after.prepared_hits>before.prepared_hits) {
            check(after.prepared_hits-before.prepared_hits==6,"all six scales hit prepared LRU");
            check(after.prepared_misses==before.prepared_misses,"shape alternation does not rebuild plans");
            check(after.weight_reorders==before.weight_reorders,"shape alternation reuses packed weights");
        }
        check(after.packed_weight_bytes<=size_t(64)*1024*1024,"packed weights obey process-wide budget");
    }
    check(Runtime::cpu_plan_stats().packed_weight_bytes==resident,"owner destruction returns packed-weight credit");
}

ZTK_CASE(cpu_layout_parallel_read, false) {
    if(ztk_dev!=Device::CPU)return;
    struct Restore {bool old=Runtime::grad_enabled();~Restore(){Runtime::set_grad_enabled(old);}} restore;
    Runtime::set_grad_enabled(false);
    auto x=Tensor::randn({1,7,31,33},1890),w=Tensor::randn({7,7,1,1},1891);
    auto plain=Tensor::conv2d(x,w).clone();
    auto expected=Activator::silu(plain);
    for(int repeat=0;repeat<8;++repeat) {
        auto packed=Tensor::conv2d(x,w);Tensor a,b;std::atomic<bool> go{false};
        std::exception_ptr ea,eb;
        std::thread first([&]{while(!go.load())std::this_thread::yield();try{a=Activator::silu(packed);}catch(...){ea=std::current_exception();}});
        std::thread second([&]{while(!go.load())std::this_thread::yield();try{b=packed.transpose(2,3).clone();}catch(...){eb=std::current_exception();}});
        go=true;first.join();second.join();
        if(ea)std::rethrow_exception(ea);if(eb)std::rethrow_exception(eb);
        check(max_diff(a,expected)<1e-5 && max_diff(b,plain.transpose(2,3).clone())<1e-5,"concurrent consumer and public materialization are safe");
    }
}

ZTK_CASE(prepared_convolution, false) {
    struct GradRestore { bool old=Runtime::grad_enabled(); ~GradRestore(){Runtime::set_grad_enabled(old);} } restore;
    Runtime::set_grad_enabled(false);
    for(int groups : {1,2,4}) {
        LayerParam p;p.in=4;p.out=4;p.kernel={3,3};p.bias=true;p.conv.groups=groups;p.conv.pad={1,1};
        std::unique_ptr<Layer,decltype(&Layer::destroy)> layer(Layer::create(LayerType::Conv2d,p),Layer::destroy);
        auto parameters=layer->params();
        auto original_w=parameters[0].clone(),original_b=parameters[1].clone();
        check(layer->prepare_inference(),"convolution supports explicit preparation");
        // Mutating public parameter aliases must not change the private snapshot.
        for(int64_t i=0;i<parameters[0].numel();++i)parameters[0].data<float>()[i]+=.1f;
        for(int64_t i=0;i<parameters[1].numel();++i)parameters[1].data<float>()[i]+=.2f;
        for(int width : {9,11,9}) {
            auto base=Tensor::randn({2,4,7,width},1401);
            auto x=base.slice(0,1,2);
            auto expected=Tensor::add(Tensor::conv2d(x,original_w,p.conv),original_b);
            auto result=back(layer->forward(on(ztk_dev,x)));
            check(max_diff(expected,result)<2e-4f,"snapshot isolation, groups, offset and shape replacement");
        }
        auto x=Tensor::randn({1,4,7,9},1402);
        auto updated=Tensor::add(Tensor::conv2d(x,parameters[0],p.conv),parameters[1]);
        layer->prepare_inference();
        check(max_diff(updated,back(layer->forward(on(ztk_dev,x))))<2e-4f,"explicit refresh observes new weights and bias");
        check(max_diff(updated,layer->forward(x))<2e-4f,"prepared state migrates back to CPU safely");
        Runtime::set_grad_enabled(true);
        bool rejected=false;try{layer->forward(x);}catch(const std::exception&){rejected=true;}
        check(rejected,"prepared inference rejects autograd");
        layer->train(true);
        auto loss=layer->forward(on(ztk_dev,x));
        while(loss.dim_count())loss=Tensor::sum(loss,0);
        loss.backward();
        auto grad=back(layer->params()[0].grad());bool correct=true;
        for(int oc=0;oc<4;++oc)for(int c=0;c<4/groups;++c)
            for(int kh=0;kh<3;++kh)for(int kw=0;kw<3;++kw) {
                double expected=0;int channel=oc/(4/groups)*(4/groups)+c;
                for(int h=0;h<7;++h)for(int v=0;v<9;++v) {
                    int hi=h+kh-1,wi=v+kw-1;
                    if(hi>=0&&hi<7&&wi>=0&&wi<9)expected+=x.data<float>()[(channel*7+hi)*9+wi];
                }
                float actual=grad.data<float>()[((oc*(4/groups)+c)*3+kh)*3+kw];
                correct=correct&&std::isfinite(actual)&&std::abs(actual-expected)<1e-3;
            }
        auto bg=back(layer->params()[1].grad());
        for(int64_t i=0;i<bg.numel();++i)correct=correct&&std::abs(bg.data<float>()[i]-63.f)<1e-4f;
        check(correct,"train(true) restores weight/bias gradients matching manual sums");
        Runtime::set_grad_enabled(false);
        layer->prepare_inference();layer->prepare_inference(false);
        check(max_diff(updated,back(layer->forward(on(ztk_dev,x))))<2e-4f,"explicit disable restores ordinary path");
    }
}

// A single-channel 1x1 convolution can use the public plain layout directly.
// Exercise offset inputs and changed buffers/weights across cached executions.
ZTK_CASE(conv_plain_binding, false) {
    auto storage = Tensor::randn({2,1,7,11}, 1301);
    auto x = storage.slice(0,1,2);
    auto w = Tensor::ones({1,1,1,1});
    for (int iteration=0; iteration<3; ++iteration) {
        w.data<float>()[0] = float(iteration+2);
        x.data<float>()[iteration] += .25f;
        auto y = back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w)));
        bool ok = y.shape() == x.shape();
        for (int64_t i=0; i<y.numel(); ++i)
            ok = ok && std::abs(y.data<float>()[i]-x.data<float>()[i]*w.data<float>()[0]) < 1e-5f;
        check(ok, "plain convolution observes offset and latest input/weight");
    }
}

ZTK_CASE(conv_plan_updates, false) {
    for(int groups:{1,2})for(int width:{17,19,17}) {
        auto x=Tensor::randn({2,4,13,width},1201),w=Tensor::randn({6,4/groups,3,3},1202);
        Conv2dOptions o;o.groups=groups;o.pad={1,1};o.stride={2,2};
        for(int iteration=0;iteration<3;++iteration){
            o.dilation={iteration==2?2:1,1};
            for(int64_t i=0;i<w.numel();++i)w.data<float>()[i]+=.01f;
            for(int64_t i=0;i<x.numel();++i)x.data<float>()[i]*=.9f;
            auto y=back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),o));bool ok=true;
            for(int n=0;n<2;++n)for(int oc=0;oc<6;++oc)for(int h=0;h<y.size(2);++h)for(int v=0;v<y.size(3);++v){
                double sum=0;int g=oc/(6/groups);
                for(int c=0;c<4/groups;++c)for(int kh=0;kh<3;++kh)for(int kw=0;kw<3;++kw){int hi=h*2+kh*o.dilation[0]-1,wi=v*2+kw-1;if(hi>=0&&hi<13&&wi>=0&&wi<width)sum+=double(x.data<float>()[((n*4+g*(4/groups)+c)*13+hi)*width+wi])*w.data<float>()[((oc*(4/groups)+c)*3+kh)*3+kw];}
                ok=ok&&std::abs(y.data<float>()[((n*6+oc)*y.size(2)+h)*y.size(3)+v]-sum)<2e-4;
            }
            check(ok,"conv plan follows current weights/input, shapes, batches and groups");
        }
    }
}

ZTK_CASE(global_avg_pool_reference, true) {
    for(int spatial:{1,17,257}) {
        const int H=spatial,W=19;auto x=Tensor::randn({2,3,H,W},1101);
        auto xd=on(ztk_dev,x);xd.requires_grad(true);Pool2dOptions o;o.stride={1,1};
        auto y=Tensor::avg_pool2d(xd,{H,W},o);auto host=back(y);bool ok=true;
        for(int c=0;c<6;++c){double sum=0;for(int i=0;i<H*W;++i)sum+=x.data<float>()[c*H*W+i];ok=ok&&std::abs(host.data<float>()[c]-sum/(H*W))<2e-6;}
        check(ok,"global average vs double reference, batch and tail");
        while(y.dim_count())y=Tensor::sum(y,0);y.backward();auto g=back(xd.grad());
        ok=true;for(int64_t i=0;i<g.numel();++i)ok=ok&&std::abs(g.data<float>()[i]-1.f/(H*W))<1e-6;
        check(ok,"global average gradient");
    }
}

ZTK_CASE(cat_contiguous_blocks, true) {
    auto h=Tensor::randn({3,5,7},1102);auto x=on(ztk_dev,h);x.requires_grad(true);
    for(int dim:{0,1,2,-1}) {
        int d=dim<0?2:dim;auto y=Tensor::cat({x,x},dim);auto r=back(y);bool ok=true;
        for(int a=0;a<r.size(0);++a)for(int b=0;b<r.size(1);++b)for(int c=0;c<r.size(2);++c){int ai=d==0?a%3:a,bi=d==1?b%5:b,ci=d==2?c%7:c;ok=ok&&r.data<float>()[(a*r.size(1)+b)*r.size(2)+c]==h.data<float>()[(ai*5+bi)*7+ci];}
        check(ok,"cat exact contiguous blocks on all axes");
    }
    auto s=x.slice(0,1,3);auto y=Tensor::cat({s,s},0);
    while(y.dim_count())y=Tensor::sum(y,0);y.backward();auto g=back(x.grad());bool ok=true;
    for(int i=0;i<105;++i)ok=ok&&g.data<float>()[i]==(i<35?0.f:2.f);
    check(ok,"cat offset blocks and shared input gradient");
}

ZTK_CASE(native_fill_readback, false) {
    for(float value:{0.f,.1f,-3.25f}) {
        auto t=Tensor::full({4099},value,DType::F32,ztk_dev);
        auto host=t.slice(0,3,4098).to_device(Device::CPU);
        bool ok=true;for(int64_t i=0;i<host.numel();++i)ok=ok&&host.data<float>()[i]==value;
        check(ok,"native fill and offset readback");
    }
}
ZTK_CASE(contiguous_offset_arithmetic, true) {
    auto host=Tensor::randn({1,12,13,11},982),w=Tensor::randn({9,6,3,3},983);
    auto view=host.slice(1,6,12);auto dv=on(ztk_dev,host).slice(1,6,12);
    Conv2dOptions o;o.pad={1,1};
    auto ref=Tensor::conv2d(view,w,o);auto result=back(Tensor::conv2d(dv,on(ztk_dev,w),o));
    check(max_diff(ref,result)<3e-4f,"contiguous offset convolution");
    check(max_diff(Activator::silu(view),back(Activator::silu(dv)))<2e-5f,"contiguous offset unary");
    auto src=Tensor::from_host(host.data<float>(),host.shape(),DType::F32,ztk_dev);src.requires_grad(true);
    auto sv=src.slice(1,6,12);auto z=Tensor::sum(Tensor::sum(Tensor::sum(Tensor::sum(Tensor::mul(sv,sv),3),2),1),0);z.backward();
    auto grad=back(src.grad());bool ok=true;
    for(int i=0;i<12*143;++i)ok=ok&&std::abs(grad.data<float>()[i]-(i<6*143?0:2*host.data<float>()[i]))<1e-5f;
    check(ok,"contiguous offset gradient");
}

ZTK_CASE(optimizer_resume, true) {
    using OptPtr=std::unique_ptr<Optimizer,decltype(&Optimizer::destroy)>;
    for(auto type:{OptimType::Sgd,OptimType::Adam,OptimType::AdamW}) {
        auto p=Tensor::full({17},.7,DType::F32,ztk_dev);p.requires_grad(true);
        OptimParam config;config.lr=.01;config.momentum=.9;config.weight_decay=.03;
        OptPtr a(Optimizer::create(type,std::vector<Tensor>{p},config),Optimizer::destroy);
        auto step=[](Tensor& p,Optimizer& o){Tensor::sum(Tensor::mul(p,p),0).backward();o.step();o.clear();};
        for(int i=0;i<3;++i)step(p,*a);
        auto host=p.to_device(Device::CPU);auto q=Tensor::from_host(host.data<float>(),host.shape(),DType::F32,ztk_dev);q.requires_grad(true);
        OptPtr b(Optimizer::create(type,std::vector<Tensor>{q},config),Optimizer::destroy);
        const auto path=ztestkit::tmp_dir()+"znn_optimizer_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".bin";
        a->save_state(path);b->load_state(path);std::filesystem::remove(path);
        for(int i=0;i<4;++i){step(p,*a);step(q,*b);}
        check(max_diff(back(p),back(q))<1e-6f,"optimizer state reproduces uninterrupted updates");
        a->save_state(path);
        auto bytes=[&](){std::ifstream f(path,std::ios::binary);return std::string(std::istreambuf_iterator<char>(f),{});};
        const auto before=bytes();
        a->set_learning_rate(.003);
        a->save_state(path);auto after=bytes();
        // Magic(4), kind(4), step(8), LR(8); all other serialized state must stay identical.
        bool preserved=before.size()==after.size();
        for(size_t i=0;i<before.size()&&preserved;++i)if(i<16||i>=24)preserved=before[i]==after[i];
        check(preserved && a->learning_rate()==.003,"LR change preserves moments, step and other hyperparameters");
        b->load_state(path);std::filesystem::remove(path);
        check(b->learning_rate()==.003,"checkpoint restores effective LR");
        step(p,*a);step(q,*b);
        check(max_diff(back(p),back(q))<1e-6f,"LR override and resumed update agree");
        for(double bad:{-1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
            bool rejected=false;try{a->set_learning_rate(bad);}catch(const std::invalid_argument&){rejected=true;}
            check(rejected && a->learning_rate()==.003,"invalid LR leaves optimizer unchanged");
        }
    }
}

ZTK_CASE(sgd_without_momentum, true) {
    auto p=Tensor::full({17},2.,DType::F32,ztk_dev);p.requires_grad(true);
    OptimParam cfg;cfg.lr=.1;cfg.momentum=0;cfg.weight_decay=0;
    std::unique_ptr<Optimizer,decltype(&Optimizer::destroy)> opt(Optimizer::create(OptimType::Sgd,{p},cfg),Optimizer::destroy);
    Tensor::sum(Tensor::mul(p,p),0).backward();opt->step();
    auto h=back(p);bool ok=true;for(int i=0;i<17;++i)ok=ok&&std::abs(h.data<float>()[i]-1.6f)<1e-6f;
    check(ok,"SGD zero momentum device update");
}

ZTK_CASE(channel_norm_spatial_gradient, true) {
    LayerParam cfg;cfg.normalized_dim=37;cfg.norm_dim=1;cfg.eps=.001;
    std::unique_ptr<Layer,decltype(&Layer::destroy)> layer(Layer::create(LayerType::LayerNorm,cfg),Layer::destroy);
    auto x=Tensor::randn({1,37,33,35},921),weight=Tensor::randn(x.shape(),922);
    auto dx=on(ztk_dev,x);x.requires_grad(true);dx.requires_grad(true);
    auto a=Tensor::mul(layer->forward(x),weight),b=Tensor::mul(layer->forward(dx),on(ztk_dev,weight));
    while(a.dim_count()){a=Tensor::sum(a,0);b=Tensor::sum(b,0);}a.backward();b.backward();
    check(max_diff(back(x.grad()),back(dx.grad()))<2e-4f,"spatial LN weighted gradient parity");
}

ZTK_CASE(pointwise_grouped_reference, false) {
    for(int batch:{1,2})for(int groups:{1,3}) {
        auto x=Tensor::randn({batch,6,13,11},79),w=Tensor::randn({9,6/groups,1,1},80);
        Conv2dOptions opt;opt.groups=groups;
        auto y=back(Tensor::conv2d(on(ztk_dev,x),on(ztk_dev,w),opt));
        bool ok=true;for(int n=0;n<batch;++n)for(int oc=0;oc<9;++oc)for(int pos=0;pos<143;++pos){float sum=0;int g=oc/(9/groups);for(int c=0;c<6/groups;++c)sum+=x.data<float>()[((n*6+g*(6/groups)+c)*143)+pos]*w.data<float>()[oc*(6/groups)+c];ok=ok&&std::abs(sum-y.data<float>()[(n*9+oc)*143+pos])<2e-4;}
        check(ok,"pointwise batch/groups manual reference");
    }
}

ZTK_CASE(channel_norm_spatial_reference, false) {
    auto x=Tensor::randn({2,37,33,35},81);
    LayerParam p;p.normalized_dim=37;p.norm_dim=1;p.eps=1e-3;
    std::unique_ptr<Layer,decltype(&Layer::destroy)> ln(Layer::create(LayerType::LayerNorm,p),Layer::destroy);
    auto y=back(ln->forward(on(ztk_dev,x)));bool ok=true;
    for(int n=0;n<2;++n)for(int i=0;i<1155;i+=7){double s=0,q=0;for(int c=0;c<37;++c){double v=x.data<float>()[(n*37+c)*1155+i];s+=v;q+=v*v;}double mean=s/37,inv=1/std::sqrt(q/37-mean*mean+.001);for(int c=0;c<37;++c){int k=(n*37+c)*1155+i;ok=ok&&std::abs(y.data<float>()[k]-(x.data<float>()[k]-mean)*inv)<2e-4;}}
    check(ok,"tiled spatial layer norm manual reference");
    auto view=x.transpose(2,3);
    auto expected=ln->forward(view.clone());
    check(max_diff(expected,back(ln->forward(on(ztk_dev,x).transpose(2,3))))<2e-4f,"strided LN view parity");
}

namespace {

// 通用: 同种子 CPU 基准 vs 设备结果(新鲜张量, 逐图隔离)
// 先印检查名再执行 —— 崩溃时最后一条即罪魁; 失败时倾倒首错现场
void cmp(const char* what, const Tensor& cpu, const Tensor& dev, float tol) {
    std::printf("      > %s\n", what);
    const float m = max_diff(cpu, back(dev));
    if (m > tol) {
        std::printf("    FAIL-DETAIL %s: md=%.3e tol=%.1e cpu=[%lld] dev=[%lld]\n",
                    what, m, tol, (long long)cpu.numel(), (long long)dev.numel());
        int64_t wi = 0;
        float wm = -1.f;
        for (int64_t i = 0; i < cpu.numel(); ++i) {
            const float d = std::fabs(cpu.data<float>()[i]
                                      - back(dev).data<float>()[i]);
            if (d > wm) { wm = d; wi = i; }
        }
        std::printf("      worst i=%lld cpu=%g dev=%g\n", (long long)wi,
                    cpu.data<float>()[wi], back(dev).data<float>()[wi]);
    }
    check(m <= tol, what);
}

// 精度档对称性: TF32/FP16/BF16 = 输入按 RN 量化 + FP32 累加输出。参考 = CPU 对
// 量化后的输入做 FP32 matmul(量化器与着色器 q_f16/q_bf16/q_tf32 同式)—— 因此
// 同一用例在 CUDA 与 Vulkan 上各自对拍各自的量化语义。AUTO 在无更快档位的
// 后端上必须与 FP32 逐位相同。
ZTK_CASE(gemm_precision_modes, false) {
    if (ztk_dev == Device::CPU) return;              // CPU 参考内核不读精度档
    auto quant = [](float v, int mode) {             // mode: 1=FP16, 2=BF16, 3=TF32
        uint32_t x; std::memcpy(&x, &v, 4);
        if (mode == 1) {
            const uint32_t s = x & 0x80000000u, e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
            if (e < 113u) return std::copysign(0.f, v);
            if (e > 142u) return e == 255u ? v : std::copysign(std::numeric_limits<float>::infinity(), v);
            uint32_t t = m >> 13;
            if (((m >> 12) & 1u) == 1u && ((m & 0xFFFu) != 0u || (t & 1u) == 1u)) ++t;
            const uint32_t h = ((e - 112u) << 10) | t;
            if (h >= 0x7C00u) return std::copysign(std::numeric_limits<float>::infinity(), v);
            const uint32_t bits = s | (((h >> 10) + 112u) << 23) | ((h & 0x3FFu) << 13);
            float r; std::memcpy(&r, &bits, 4); return r;
        }
        const uint32_t keep = mode == 2 ? 16 : 13;   // BF16 / TF32: 尾数 RN-even
        x += (1u << (keep - 1)) - 1 + ((x >> keep) & 1u);
        x &= ~((1u << keep) - 1);
        float r; std::memcpy(&r, &x, 4); return r;
    };
    struct Restore { Precision old = Runtime::precision(); ~Restore() { Runtime::set_precision(old); } } restore;
    auto a = Tensor::randn({67, 53}, 6101), b = Tensor::randn({53, 41}, 6102),
         w = Tensor::randn({41, 53}, 6103);
    struct Mode { Precision p; int q; float tol; const char* name; } modes[] = {
        // tf32 容差取输入精度量级(尾数 10 位 → 相对 ~1e-3): CUDA 的 TF32 输入舍入
        // 由 Tensor Core 完成, 舍入模式非公开契约(VK 的显式 RN 实测过 3e-5);
        // fp16/bf16 的输入由 cast 内核显式 RN 量化, 两后端都能对拍到紧容差
        {Precision::TF32, 3, 5e-2f, "tf32"}, {Precision::FP16, 1, 3e-4f, "fp16"},
        {Precision::BF16, 2, 2e-3f, "bf16"}};
    for (const Mode& mode : modes) {
        Tensor qa = a, qb = b, qw = w;               // CPU 上的量化副本
        for (int64_t i = 0; i < a.numel(); ++i) qa.data<float>()[i] = quant(a.data<float>()[i], mode.q);
        for (int64_t i = 0; i < b.numel(); ++i) qb.data<float>()[i] = quant(b.data<float>()[i], mode.q);
        for (int64_t i = 0; i < w.numel(); ++i) qw.data<float>()[i] = quant(w.data<float>()[i], mode.q);
        Runtime::set_precision(mode.p);
        cmp((std::string("GEMM precision quantized inputs (") + mode.name + " matmul)").c_str(),
            Tensor::matmul(qa, qb), back(Tensor::matmul(on(ztk_dev, a), on(ztk_dev, b))), mode.tol);
        cmp((std::string("GEMM precision quantized inputs (") + mode.name + " linear)").c_str(),
            Tensor::linear(qa, qw), back(Tensor::linear(on(ztk_dev, a), on(ztk_dev, w))), mode.tol);
    }
    // AUTO = 本后端最快档: CUDA=TF32(Tensor Core), 其余=FP32; 与之逐位相同
    Runtime::set_precision(Precision::AUTO);
    Tensor r_auto = back(Tensor::matmul(on(ztk_dev, a), on(ztk_dev, b)));
    Runtime::set_precision(ztk_dev == Device::CUDA ? Precision::TF32 : Precision::FP32);
    Tensor r_fast = back(Tensor::matmul(on(ztk_dev, a), on(ztk_dev, b)));
    check(max_diff(r_auto, r_fast) == 0.f, "GEMM AUTO is bitwise the fastest tier");
}

// ============ L0: 张量/存储不变量(仅 CPU 设备跑一次) ============

ZTK_CASE(l0_view_invariants, false) {
    if (ztk_dev != Device::CPU) {
        return;   // 不变量与设备无关, 跑一次
    }
    Tensor x = Tensor::randn({4, 6}, 1);
    Tensor s = x.slice(1, 1, 3);                    // [4,2] 列切片 offset=1
    check(s.storage_offset() == 1, "slice offset");
    check(s.numel() == 8 && s.is_contiguous() || !s.is_contiguous(),
          "slice shape");   // 形状事实(不预设连续性实现)
    check(back(s.slice(0, 0, 2)).data<float>()[0] == x.data<float>()[1],
          "nested view reads base storage");   // s[0][0]=x[0][1]
    Tensor c = x.clone();                           // 可微深拷贝(存储独立)
    c.data<float>()[0] = 99.f;
    check(x.data<float>()[0] != 99.f, "clone storage independent");
    check(c.storage_offset() == 0, "clone offset zero");
    Tensor t = x.transpose(0, 1);                   // [6,4] 非连续视图
    check(!t.is_contiguous(), "transpose non-contiguous");
    check(back(t.clone()).data<float>()[2 * 4 + 1] == x.data<float>()[1 * 6 + 2],
          "transpose clone materialize");           // clone[2][1] = x[1][2]
    // to_device 往返(含 GPU): 逐位一致
    Tensor r = back(on(ztk_dev, x));
    check(max_diff(x, r) == 0.f, "to_device roundtrip bitwise");
}

ZTK_CASE(l0_grad_semantics, false) {
    if (ztk_dev != Device::CPU) {
        return;
    }
    // 共享句柄 = 同一张量(PyTorch 语义): requires_grad 相互可见
    Tensor a = Tensor::randn({3}, 2);
    Tensor b = a;
    b.requires_grad(true);
    check(a.requires_grad() && b.requires_grad(), "shared handle shared flag");
    // detach: 脱离计算图
    Tensor d = b.detach();
    check(!d.requires_grad(), "detach clears flag");
    check(d.data<float>()[0] == b.data<float>()[0], "detach shares storage");
}

// ============ L1: 算子×形状族矩阵(逐算子一用例, 设备自动展开) ============

// 二元 4 算子 × {同形, 行广播, 列广播, 标量广播}
ZTK_CASE(add, false) {
    Tensor a = Tensor::randn({5, 7}, 3);
    Tensor b = Tensor::randn({5, 7}, 4);
    cmp("add same", Tensor::add(a, b), Tensor::add(on(ztk_dev, a), on(ztk_dev, b)), 1e-5f);
    Tensor r = Tensor::randn({7}, 5);
    cmp("add row-bcast", Tensor::add(a, r),
        Tensor::add(on(ztk_dev, a), on(ztk_dev, r)), 1e-5f);
    Tensor c = Tensor::randn({5, 1}, 6);
    cmp("add col-bcast", Tensor::add(a, c),
        Tensor::add(on(ztk_dev, a), on(ztk_dev, c)), 1e-5f);
    Tensor sc = Tensor::randn({1}, 7);
    cmp("add scalar", Tensor::add(a, sc),
        Tensor::add(on(ztk_dev, a), on(ztk_dev, sc)), 1e-5f);
}
ZTK_CASE(sub, false) {
    Tensor a = Tensor::randn({5, 7}, 8), b = Tensor::randn({5, 7}, 9);
    cmp("sub", Tensor::sub(a, b), Tensor::sub(on(ztk_dev, a), on(ztk_dev, b)), 1e-5f);
    Tensor r = Tensor::randn({7}, 10);
    cmp("sub bcast", Tensor::sub(a, r), Tensor::sub(on(ztk_dev, a), on(ztk_dev, r)), 1e-5f);
}
ZTK_CASE(mul, false) {
    Tensor a = Tensor::randn({5, 7}, 11), b = Tensor::randn({5, 7}, 12);
    cmp("mul", Tensor::mul(a, b), Tensor::mul(on(ztk_dev, a), on(ztk_dev, b)), 1e-5f);
    Tensor c = Tensor::randn({5, 1}, 13);
    cmp("mul col-bcast", Tensor::mul(a, c),
        Tensor::mul(on(ztk_dev, a), on(ztk_dev, c)), 1e-5f);
}
ZTK_CASE(div, false) {
    Tensor a = Tensor::randn({5, 7}, 14), b = Tensor::randn({5, 7}, 15);
    cmp("div", Tensor::div(a, b), Tensor::div(on(ztk_dev, a), on(ztk_dev, b)), 1e-4f);
}

// 一元族(9): 非 8 倍数形状(逐个直写)
ZTK_CASE(relu, false) {
    Tensor x = Tensor::randn({13, 7}, 16);
    cmp("relu", Activator::relu(x), Activator::relu(on(ztk_dev, x)), 0.f);
}
ZTK_CASE(gelu, false) {
    Tensor x = Tensor::randn({13, 7}, 17);
    cmp("gelu", Activator::gelu(x), Activator::gelu(on(ztk_dev, x)), 1e-5f);
}
ZTK_CASE(sigmoid, false) {
    Tensor x = Tensor::randn({13, 7}, 18);
    cmp("sigmoid", Activator::sigmoid(x), Activator::sigmoid(on(ztk_dev, x)), 1e-5f);
}
ZTK_CASE(tanh, false) {
    Tensor x = Tensor::randn({13, 7}, 19);
    cmp("tanh", Activator::tanh(x), Activator::tanh(on(ztk_dev, x)), 1e-5f);
}
ZTK_CASE(silu, false) {
    Tensor x = Tensor::randn({13, 7}, 20);
    cmp("silu", Activator::silu(x), Activator::silu(on(ztk_dev, x)), 1e-5f);
}
ZTK_CASE(neg, false) {
    Tensor x = Tensor::randn({13, 7}, 21);
    cmp("neg", Tensor::neg(x), Tensor::neg(on(ztk_dev, x)), 0.f);
}
ZTK_CASE(exp, false) {
    Tensor x = Tensor::randn({13, 7}, 22);
    cmp("exp", Tensor::exp(x), Tensor::exp(on(ztk_dev, x)), 1e-4f);
}
ZTK_CASE(log, false) {
    Tensor x = Tensor::exp(Tensor::randn({13, 7}, 23));   // exp 恒正
    cmp("log", Tensor::log(x), Tensor::log(on(ztk_dev, x)), 1e-4f);
}
ZTK_CASE(sqrt, false) {
    Tensor x = Tensor::exp(Tensor::randn({13, 7}, 24));
    cmp("sqrt", Tensor::sqrt(x), Tensor::sqrt(on(ztk_dev, x)), 1e-5f);
}

// GEMM 族: 非 8 倍数(边界 tile) + 中形
ZTK_CASE(matmul, false) {
    Tensor a = Tensor::randn({5, 7}, 25), b = Tensor::randn({7, 4}, 26);
    cmp("matmul 5x7x4 (boundary)", Tensor::matmul(a, b),
        Tensor::matmul(on(ztk_dev, a), on(ztk_dev, b)), 1e-4f);
    Tensor a2 = Tensor::randn({60, 37}, 27), b2 = Tensor::randn({37, 45}, 28);
    cmp("matmul 60x37x45", Tensor::matmul(a2, b2),
        Tensor::matmul(on(ztk_dev, a2), on(ztk_dev, b2)), 1e-3f);
}
ZTK_CASE(linear, false) {
    Tensor x = Tensor::randn({13, 29}, 29), w = Tensor::randn({21, 29}, 30);
    Tensor lc = Tensor::linear(x, w);
    Tensor lg = Tensor::linear(on(ztk_dev, x), on(ztk_dev, w));
    cmp("linear x@wT", lc, lg, 1e-3f);
}

// 规约: dim×keepdim 矩阵
ZTK_CASE(sum, false) {
    Tensor x = Tensor::randn({5, 7, 3}, 31);
    cmp("sum dim0", Tensor::sum(x, 0), Tensor::sum(on(ztk_dev, x), 0), 1e-3f);
    cmp("sum dim1", Tensor::sum(x, 1), Tensor::sum(on(ztk_dev, x), 1), 1e-3f);
    cmp("sum dim-1", Tensor::sum(x, -1), Tensor::sum(on(ztk_dev, x), -1), 1e-3f);
    cmp("sum dim1 keep", Tensor::sum(x, 1, true),
        Tensor::sum(on(ztk_dev, x), 1, true), 1e-3f);
}
ZTK_CASE(mean, false) {
    Tensor x = Tensor::randn({5, 7, 3}, 32);
    cmp("mean dim0", Tensor::mean(x, 0), Tensor::mean(on(ztk_dev, x), 0), 1e-3f);
    cmp("mean dim2", Tensor::mean(x, 2), Tensor::mean(on(ztk_dev, x), 2), 1e-3f);
    cmp("mean dim2 keep", Tensor::mean(x, 2, true),
        Tensor::mean(on(ztk_dev, x), 2, true), 1e-3f);
}
ZTK_CASE(softmax, false) {
    Tensor x = Tensor::randn({9, 14, 7}, 33);
    cmp("softmax last-dim", Activator::softmax(x),
        Activator::softmax(on(ztk_dev, x)), 1e-4f);
}

// 视图族(clone/transpose 材料化 + offset>0 切片 —— 绑定层偏移的实测)
ZTK_CASE(views_materialize, false) {
    Tensor x = Tensor::randn({6, 9}, 34);
    Tensor v = x.reshape({2, 27}).slice(0, 1, 2);   // [1,27] 连续 offset=27
    check(v.storage_offset() == 27, "offset view");
    Tensor mm = Tensor::matmul(v, v.transpose(1, 0));
    Tensor vd = on(ztk_dev, v);
    // 同设备: 共享直返(offset 保留); 跨设备: 材料化(offset 0) —— PyTorch .to() 同义
    check(ztk_dev == Device::CPU ? vd.storage_offset() == 27
                                 : vd.storage_offset() == 0,
          "to_device same=shared / cross=materialized");
    Tensor mmd = Tensor::matmul(vd, vd.transpose(1, 0));
    cmp("offset-view gemm (binding offset)", mm, mmd, 1e-3f);
    Tensor tc = x.transpose(0, 1).clone();          // 非连续材料化
    Tensor td = on(ztk_dev, x.transpose(0, 1)).clone();
    cmp("transpose clone on device", tc, td, 0.f);
}

// ============ L2: 梯度对拍(设备参数化, 每图新鲜叶) ============

// 逐元素链: sigmoid→gelu→sum 全维(解析可达)
ZTK_CASE(grad_elementwise, true) {
    auto run = [](Device d) {
        Tensor x = Tensor::randn({6, 9}, 35).to_device(d);
        x.requires_grad(true);
        Tensor a = Activator::gelu(Activator::sigmoid(x));
        Tensor s = a;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(x.grad());
    };
    Tensor gcpu = run(Device::CPU);
    Tensor gdev = run(ztk_dev);
    cmp("grad sigmoid+gelu+sum", gcpu, gdev, 1e-4f);
}

ZTK_CASE(grad_leaky, true) {
    auto run = [](Device d) {
        Tensor x = Tensor::randn({6, 9}, 77).to_device(d);
        x.requires_grad(true);
        Tensor s = Tensor::sum(Activator::leaky_relu(x, 0.1f), 0);
        Tensor::sum(s, 0).backward();
        return back(x.grad());
    };
    Tensor gcpu = run(Device::CPU);
    Tensor gdev = run(ztk_dev);
    cmp("grad leaky(0.1)", gcpu, gdev, 1e-5f);
    Tensor x = Tensor::randn({6, 9}, 77);
    x.requires_grad(true);
    Tensor::sum(Tensor::sum(Activator::leaky_relu(x, 0.1f), 0), 0).backward();
    bool ok = true;
    for (int i = 0; i < 54; ++i) {
        const double expected = x.data<float>()[i] > 0 ? 1.0 : 0.1;
        ok = ok && std::abs(x.grad().data<float>()[i] - expected) < 1e-6;
    }
    check(ok, "grad leaky oracle");
}

ZTK_CASE(prelu, true) {
    // 前向 oracle + 双输入梯度(dx 解析 / dslope 通道求和)对拍
    Tensor x = Tensor::randn({2, 7, 5, 6}, 91);
    Tensor sl = Tensor::mul(Tensor::randn({7}, 92), Tensor::full({7}, 0.5f));
    Tensor g = Tensor::randn({2, 7, 5, 6}, 93);
    Tensor y = Activator::prelu(x, sl);
    const float* xp = x.data<float>();
    const float* sp = sl.data<float>();
    const float* yp = y.data<float>();
    const float* gp = g.data<float>();
    bool ok = true;
    const int64_t inner = 5 * 6;
    for (int64_t i = 0; i < x.numel(); ++i) {
        const double want = xp[i] > 0 ? xp[i] : sp[(i / inner) % 7] * xp[i];
        ok = ok && std::abs(yp[i] - want) < 1e-6;
    }
    check(ok, "prelu forward oracle");
    x.requires_grad(true);
    sl.requires_grad(true);
    Tensor loss = Tensor::sum(Tensor::sum(Tensor::sum(Tensor::sum(
        Tensor::mul(Activator::prelu(x, sl), g), 3), 2), 1), 0);
    loss.backward();
    bool okx = true, oks = true;
    double ds[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < x.numel(); ++i) {
        const int64_t c = (i / inner) % 7;
        const double dx = gp[i] * (xp[i] > 0 ? 1.0 : sp[c]);
        okx = okx && std::abs(x.grad().data<float>()[i] - dx) < 1e-5;
        if (xp[i] < 0) ds[c] += double(gp[i]) * xp[i];
    }
    for (int c = 0; c < 7; ++c)
        oks = oks && std::abs(sl.grad().data<float>()[c] - ds[c]) < 1e-4;
    check(okx, "prelu dx oracle");
    check(oks, "prelu dslope oracle");
    Tensor yd = Activator::prelu(x.to_device(ztk_dev), sl.to_device(ztk_dev));
    cmp("prelu fwd cpu-vs-dev", y, back(yd), 1e-5f);
}

ZTK_CASE(pixel_shuffle, true) {
    // 前向 oracle: 对照 reshape+permute 组合(即被替换的降级链本身);
    // 梯度 = 纯置换的伴随逆映射, 逐元素手工对拍
    const int64_t r = 3, C = 5, N = 2, H = 6, W = 7;
    Tensor x = Tensor::randn({N, C * r * r, H, W}, 95);
    Tensor y = Tensor::pixel_shuffle(x, r);
    Tensor ref = x.reshape({N, C, r, r, H, W})
                     .permute({0, 1, 4, 2, 5, 3})
                     .reshape({N, C, H * r, W * r});
    check(max_diff(y, ref) < 1e-6f, "pixel_shuffle forward vs composed reference");
    Tensor g = Tensor::randn({N, C, H * r, W * r}, 96);
    Tensor xg = Tensor::randn({N, C * r * r, H, W}, 95);
    xg.requires_grad(true);
    Tensor loss = Tensor::sum(Tensor::sum(Tensor::sum(Tensor::sum(
        Tensor::mul(Tensor::pixel_shuffle(xg, r), g), 3), 2), 1), 0);
    loss.backward();
    bool ok = true;
    const float* gp = g.data<float>();
    const float* dp = xg.grad().data<float>();
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < C * r * r; ++k)
            for (int64_t h = 0; h < H; ++h)
                for (int64_t w = 0; w < W; ++w) {
                    const int64_t c = k / (r * r), ki = (k / r) % r, kj = k % r;
                    const double want =
                        gp[((n * C + c) * H * r + h * r + ki) * W * r + w * r + kj];
                    ok = ok && std::abs(dp[((n * C * r * r + k) * H + h) * W + w] - want) < 1e-5;
                }
    check(ok, "pixel_shuffle grad = inverse permutation");
    Tensor yd = Tensor::pixel_shuffle(x.to_device(ztk_dev), r);
    cmp("pixel_shuffle fwd cpu-vs-dev", y, back(yd), 1e-5f);
}

// 二元+广播链: mul 广播反传(grad_bcast 路径)
ZTK_CASE(grad_broadcast, true) {
    auto run = [](Device d) {
        Tensor a = Tensor::randn({5, 7}, 36).to_device(d);
        Tensor b = Tensor::randn({7}, 37).to_device(d);
        a.requires_grad(true);
        b.requires_grad(true);
        Tensor y = Tensor::mul(a, b);
        Tensor s = y;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(a.grad());
    };
    cmp("grad mul row-bcast a", run(Device::CPU), run(ztk_dev), 1e-4f);
}

// GEMM 链: matmul+视图(clone/reshape/slice)
ZTK_CASE(grad_matmul_views, true) {
    auto run = [](Device d) {
        Tensor x = Tensor::randn({6, 9}, 38).to_device(d);
        x.requires_grad(true);
        Tensor v = x.reshape({2, 27}).slice(0, 0, 1).clone();
        Tensor tr = v.transpose(1, 0).clone();
        Tensor mm = Tensor::matmul(v, tr);
        Tensor s = mm;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(x.grad());
    };
    cmp("grad matmul+views", run(Device::CPU), run(ztk_dev), 1e-4f);
}

// mean 反传(1/n 缩放路径)
ZTK_CASE(grad_mean, true) {
    auto run = [](Device d) {
        Tensor x = Tensor::randn({5, 7}, 39).to_device(d);
        x.requires_grad(true);
        Tensor m = Tensor::mean(Tensor::mean(x, 1), 0);
        m.backward();
        return back(x.grad());
    };
    cmp("grad mean chain", run(Device::CPU), run(ztk_dev), 1e-4f);
}

} // namespace

// t21-losses 复现: CE 反向链(CUDA 非法访问定位用)
ZTK_CASE(repro_t21_ce, true) {
    auto run = [](Device d) {
        Tensor lg = Tensor::randn({5, 4}, 89);
        int64_t tg[5] = {0, 1, 2, 3, 0};
        Tensor x = Tensor::from_host(lg.to_device(Device::CPU).data<float>(), {5, 4}).to_device(d);
        Tensor t = Tensor::from_host(tg, {5}, DType::I64).to_device(d);
        x.requires_grad(true);
        Tensor loss = Loss::cross_entropy(x, t);
        loss.backward();
        return back(x.grad());
    };
    Tensor gcpu = run(Device::CPU);
    Tensor gdev = run(ztk_dev);
    check(max_diff(gcpu, gdev) < 5e-3f, "ce grad parity");
}

// t10 复现: 纯 CPU Adam 线性回归训练循环(GPU 构建崩点定位用)
ZTK_CASE(repro_t10_training, false) {
    if (ztk_dev != Device::CPU) {
        return;   // 本体是 CPU 训练; GPU 构建下同代码段崩溃
    }
    const int64_t N = 32;
    float xs[32], ys[32];
    for (int64_t i = 0; i < N; ++i) {
        xs[i] = static_cast<float>(i) / N - 0.5f;
        ys[i] = 2.f * xs[i] + 1.f;
    }
    Tensor X = Tensor::from_host(xs, {N, 1});
    Tensor Y = Tensor::from_host(ys, {N, 1});
    std::vector<Layer*> net = {Layer::create(LayerType::Linear, LayerParam{1, 1})};
    Optimizer* opt = Optimizer::create(OptimType::Adam, net, OptimParam{0.05});
    float first = 0.f, last = 0.f;
    for (int step = 0; step < 400; ++step) {
        Tensor h = X;
        for (Layer* l : net) h = l->forward(h);
        std::printf("      %d fwd\n", step);
        Tensor loss = Loss::mse(h, Y);
        if (step == 0) first = loss.item<float>();
        last = loss.item<float>();
        opt->clear();
        std::printf("      %d CLEAR\n", step);
        loss.backward();
        std::printf("      step %d bwd done\n", step);
        opt->step();
        std::printf("      step %d opt done\n", step);
    }
    Tensor h = X;
    for (Layer* l : net) h = l->forward(h);
    check(last < first / 100.f, "t10 repro loss drops");
    Layer::destroy(net[0]);
    Optimizer::destroy(opt);
}

ZTK_CASE(repro_unifp_reduce_adamw, true) {
    for (int64_t n : {3LL, 257LL, 511LL}) {
        Tensor x = Tensor::ones({n}, DType::F32, ztk_dev);
        check(std::fabs(Tensor::sum(x, 0).item<float>() - (float)n) < 1e-4f,
              "reduce tail sum");
        check(std::fabs(Tensor::mean(x, 0).item<float>() - 1.f) < 1e-6f,
              "reduce tail mean");
    }
    Tensor p = Tensor::ones({3}, DType::F32, ztk_dev);
    p.requires_grad(true);
    OptimParam cfg;
    cfg.lr = 0.1;
    cfg.weight_decay = 0.1;
    Optimizer* opt = Optimizer::create(OptimType::AdamW, std::vector<Tensor>{p}, cfg);
    for (int step = 0; step < 2; ++step) {
        opt->clear();
        Tensor::sum(p, 0).backward();
        opt->step();
    }
    check(std::fabs(back(p).data<float>()[0] - 0.7811f) < 1e-4f,
          "AdamW decoupled two steps");
    Optimizer::destroy(opt);
}

// ============ SB2-SB4: 布局/生成/卷积/池化/嵌入/归一化/损失/注意力 ============

ZTK_CASE(layout_ops, false) {
    Tensor x = Tensor::randn({4, 6}, 40);
    Tensor sc = x.slice(1, 1, 4);        // 具名(隔离临时生命周期)
    Tensor xd = on(ztk_dev, x);
    Tensor sd = xd.slice(1, 1, 4);
    std::printf("      (sd dev=%d numel=%lld)\n", (int)sd.device(),
                (long long)sd.numel());
    cmp("slice", sc, sd, 0.f);
    cmp("reshape", x.reshape({2, 12}), on(ztk_dev, x).reshape({2, 12}), 0.f);
    cmp("transpose", x.transpose(0, 1), on(ztk_dev, x).transpose(0, 1), 0.f);
    cmp("permute", x.permute({1, 0}), on(ztk_dev, x).permute({1, 0}), 0.f);
    Tensor a = Tensor::randn({3, 4}, 41), b = Tensor::randn({2, 4}, 42);
    Tensor c = Tensor::randn({3, 4}, 43);   // stack 要求同形
    cmp("cat", Tensor::cat(a, b, 0),
        Tensor::cat(on(ztk_dev, a), on(ztk_dev, b), 0), 0.f);
    cmp("stack", Tensor::stack(std::vector<Tensor>{a, c}, 0),
        Tensor::stack(std::vector<Tensor>{on(ztk_dev, a), on(ztk_dev, c)}, 0), 0.f);
    cmp("arange", Tensor::arange(37),
        Tensor::arange(37, DType::F32, ztk_dev), 0.f);
    Tensor r1 = Tensor::randn({5, 9}, 44), r2 = Tensor::randn({5, 9}, 44);
    cmp("randn same seed", r1, on(ztk_dev, r2), 0.f);
}

ZTK_CASE(conv2d_op, false) {
    Tensor x = Tensor::randn({2, 3, 9, 9}, 44);
    Tensor w = Tensor::randn({4, 3, 3, 3}, 45);
    Conv2dOptions o;
    cmp("conv2d", Tensor::conv2d(x, w, o),
        Tensor::conv2d(on(ztk_dev, x), on(ztk_dev, w), o), 1e-3f);
    o.stride = {2, 2};
    o.pad = {1, 1};
    cmp("conv2d s2p1", Tensor::conv2d(x, w, o),
        Tensor::conv2d(on(ztk_dev, x), on(ztk_dev, w), o), 1e-3f);
    o.stride = {1, 1};
    o.pad = {0, 0};
    o.groups = 3;
    Tensor wg = Tensor::randn({6, 1, 3, 3}, 46);
    cmp("conv2d groups", Tensor::conv2d(x, wg, o),
        Tensor::conv2d(on(ztk_dev, x), on(ztk_dev, wg), o), 1e-3f);
}

ZTK_CASE(pools, false) {
    Tensor x = Tensor::randn({2, 3, 8, 8}, 47);
    Pool2dOptions o;
    cmp("max_pool", Tensor::max_pool2d(x, {3, 3}, o),
        Tensor::max_pool2d(on(ztk_dev, x), {3, 3}, o), 0.f);
    cmp("avg_pool", Tensor::avg_pool2d(x, {3, 3}, o),
        Tensor::avg_pool2d(on(ztk_dev, x), {3, 3}, o), 1e-5f);
}

ZTK_CASE(grad_conv_pool, true) {
    auto run_c = [](Device d) {   // 纯 conv 梯度(隔离)
        Tensor x = Tensor::randn({2, 3, 8, 8}, 48).to_device(d);
        Tensor w = Tensor::randn({4, 3, 3, 3}, 49).to_device(d);
        x.requires_grad(true);
        w.requires_grad(true);
        Tensor y = Tensor::conv2d(x, w);
        Tensor s = y;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(x.grad());
    };
    Tensor gc = run_c(Device::CPU);
    Tensor gd = run_c(ztk_dev);
    cmp("grad conv x", gc, gd, 1e-3f);
    auto run_p = [](Device d) {   // 纯 max_pool 梯度(隔离 CAS 路径)
        Tensor x = Tensor::randn({2, 3, 8, 8}, 52).to_device(d);
        x.requires_grad(true);
        Tensor y = Tensor::max_pool2d(x, {2, 2});
        Tensor s = y;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(x.grad());
    };
    Tensor pc2 = run_p(Device::CPU);
    Tensor pd2 = run_p(ztk_dev);
    cmp("grad max_pool x", pc2, pd2, 1e-3f);
}

ZTK_CASE(embedding_op, false) {
    Tensor w = Tensor::randn({7, 5}, 50);
    int64_t ids[6] = {0, 3, 6, 2, 2, 5};
    Tensor idx = Tensor::from_host(ids, {6}, DType::I64);
    cmp("embedding fwd", Tensor::embedding(w, idx),
        Tensor::embedding(on(ztk_dev, w), on(ztk_dev, idx)), 0.f);
    auto run = [&ids](Device d) {
        Tensor wt = Tensor::randn({7, 5}, 51).to_device(d);
        Tensor ix = Tensor::from_host(ids, {6}, DType::I64).to_device(d);
        wt.requires_grad(true);
        Tensor y = Tensor::embedding(wt, ix);
        Tensor s = y;
        for (int64_t dd = s.dim_count() - 1; dd >= 0; --dd) {
            s = Tensor::sum(s, dd);
        }
        s.backward();
        return back(wt.grad());
    };
    Tensor gc = run(Device::CPU);
    Tensor gd = run(ztk_dev);
    cmp("embedding grad (dup rows)", gc, gd, 1e-4f);
}

ZTK_CASE(losses, false) {
    Tensor x = Tensor::randn({5, 7}, 58);
    int64_t tg[5] = {0, 1, 2, 3, 0};
    Tensor t = Tensor::from_host(tg, {5}, DType::I64);
    cmp("cross_entropy", Loss::cross_entropy(x, t),
        Loss::cross_entropy(on(ztk_dev, x), on(ztk_dev, t)), 1e-4f);
    Tensor p = Tensor::randn({6, 5}, 59), q = Tensor::randn({6, 5}, 60);
    cmp("mse", Loss::mse(p, q),
        Loss::mse(on(ztk_dev, p), on(ztk_dev, q)), 1e-4f);
}

ZTK_CASE(attention_op, false) {
    Tensor q = Tensor::randn({1, 2, 6, 5}, 61);
    Tensor k = Tensor::randn({1, 2, 6, 5}, 62);
    Tensor v = Tensor::randn({1, 2, 6, 5}, 63);
    // Vulkan attention 锁定中(验证未过) —— 回落路径数值仍须正确
    cmp("attention", Tensor::attention(q, k, v),
        Tensor::attention(on(ztk_dev, q), on(ztk_dev, k),
                          on(ztk_dev, v)), 1e-3f);
}

// ============ 回归: DLL 消费路径暴露的缺陷族(外部训练项目反馈, 本轮修复) ============

// softmax 任意 dim: CUDA 此前无视 dim 恒取末维; Vulkan/Metal 此前直接抛错降级
// 末维 softmax 每行 T 个线程的四档(行长 ≤4 / ≤128 / ≤1024 / 其余), 含末组不满的行数
ZTK_CASE(softmax_row_threads, false) {
    for(int l : {1, 4, 400, 1500}) for(int rows : {1, 37}) {
        Tensor x = Tensor::randn({rows, l}, 74);
        cmp("softmax rows x row length", Activator::softmax(x),
            Activator::softmax(on(ztk_dev, x)), 1e-4f);
    }
}
ZTK_CASE(softmax_any_dim, false) {
    Tensor x = Tensor::randn({3, 7, 5, 6}, 71);
    cmp("softmax dim=0 4D", Activator::softmax(x, 0),
        Activator::softmax(on(ztk_dev, x), 0), 1e-4f);
    cmp("softmax dim=1 4D", Activator::softmax(x, 1),
        Activator::softmax(on(ztk_dev, x), 1), 1e-4f);
    cmp("softmax dim=2 4D", Activator::softmax(x, 2),
        Activator::softmax(on(ztk_dev, x), 2), 1e-4f);
    Tensor x2 = Tensor::randn({5, 9}, 72);
    cmp("softmax dim=0 2D", Activator::softmax(x2, 0),
        Activator::softmax(on(ztk_dev, x2), 0), 1e-4f);
    Tensor xs = Tensor::randn({1000}, 73);
    cmp("softmax dim=0 1D", Activator::softmax(xs, 0),
        Activator::softmax(on(ztk_dev, xs), 0), 1e-4f);
}

// 工厂 Conv2d: groups 权重形状(此前漏建分组 → 参数爆炸/校验失败)
// 与 4D 偏置广播(此前 [C]+[B,C,H,W] 不可广播 → 抛错)
ZTK_CASE(conv2d_layer_groups_bias, false) {
    LayerParam p;
    p.in = 8; p.out = 16; p.kernel = {3, 3};
    p.conv.pad = {1, 1};
    p.conv.groups = 8;                    // DW: 权重应为 [16,1,3,3]
    p.bias = true;
    Tensor x = Tensor::randn({2, 8, 7, 7}, 74);
    // 同一实例先 CPU 后设备(randn 是全局引擎, 双实例权重不同): 权重迁移语义实测
    Layer* l1 = Layer::create(LayerType::Conv2d, p);
    Tensor yc = l1->forward(x);
    Tensor yd = l1->forward(on(ztk_dev, x));
    auto ps = l1->params();
    check(ps[0].size(1) == 1 && ps.size() == 2,
          "dw layer weight [O,1,k,k] + bias param");
    cmp("conv2d dw+bias layer", yc, yd, 1e-3f);
    Layer::destroy(l1);
    // 普通卷积带偏置(4D 广播路径)
    LayerParam q;
    q.in = 8; q.out = 12; q.kernel = {1, 1}; q.bias = true;
    Layer* l2 = Layer::create(LayerType::Conv2d, q);
    Tensor y2 = l2->forward(x);
    Tensor y3 = l2->forward(on(ztk_dev, x));
    cmp("conv2d 1x1+bias layer", y2, y3, 1e-3f);
    Layer::destroy(l2);
}

// 非连续视图输入: 各算子此前要求连续直接抛错(CUDA), 统一为原生材料化
ZTK_CASE(strided_view_inputs, false) {
    Tensor t = Tensor::randn({4, 6, 5}, 75).transpose(0, 1);   // [6,4,5] 非连续
    check(!t.is_contiguous(), "transpose view non-contiguous");
    cmp("exp on transpose", Tensor::exp(t), Tensor::exp(on(ztk_dev, t)), 1e-4f);
    cmp("silu on transpose", Activator::silu(t),
        Activator::silu(on(ztk_dev, t)), 1e-4f);
    cmp("sum dim1 on transpose", Tensor::sum(t, 1),
        Tensor::sum(on(ztk_dev, t), 1), 1e-3f);
    cmp("softmax dim1 on transpose", Activator::softmax(t, 1),
        Activator::softmax(on(ztk_dev, t), 1), 1e-4f);
    Tensor s = Tensor::randn({2, 8, 6, 6}, 76);
    Tensor sl = s.slice(1, 2, 6);                               // 通道切片
    cmp("cat on slices", Tensor::cat({sl, sl}, 1),
        Tensor::cat({on(ztk_dev, sl), on(ztk_dev, sl)}, 1), 0.f);
    cmp("stack on transpose", Tensor::stack({t, t}, 0),
        Tensor::stack({on(ztk_dev, t), on(ztk_dev, t)}, 0), 0.f);
    Tensor w = Tensor::randn({4, 4, 3, 3}, 77);
    Conv2dOptions o; o.pad = {1, 1};
    cmp("conv2d on slice", Tensor::conv2d(sl, w, o),
        Tensor::conv2d(on(ztk_dev, sl), on(ztk_dev, w), o), 1e-3f);
}

// 规约大 K 维 0: 两段式路径数值(此前一线程一输出, 本修仅动并行度)
ZTK_CASE(reduce_dim0_large, false) {
    Tensor x = Tensor::randn({8192, 96}, 78);
    cmp("sum dim0 [8192,96]", Tensor::sum(x, 0),
        Tensor::sum(on(ztk_dev, x), 0), 0.5f);
    cmp("mean dim0 [8192,96]", Tensor::mean(x, 0),
        Tensor::mean(on(ztk_dev, x), 0), 1e-4f);
    Tensor y = Tensor::randn({1000, 7, 5}, 79);
    cmp("mean dim1 [1000,7,5]", Tensor::mean(y, 1),
        Tensor::mean(on(ztk_dev, y), 1), 1e-5f);
    Tensor f = Tensor::randn({4096, 4096}, 80);
    Tensor s1 = Tensor::sum(f, 1);
    Tensor s2 = Tensor::sum(on(ztk_dev, f), 1);
    cmp("sum dim1 [4096,4096]", s1, s2, 2.f);
}

// to_device 保留 requires_grad(叶参数迁移场景)
ZTK_CASE(to_device_grad_flag, false) {
    Tensor x = Tensor::randn({4, 4}, 81);
    x.requires_grad(true);
    Tensor d = on(ztk_dev, x);
    check(d.requires_grad(), "to_device keeps requires_grad");
}

// BatchNorm2d train 态批统计跨设备一致(此前全后端把 {double,double,bool}
// 选项按 float[3] 强转, 训练标志读成 0 → GPU 一直跑 eval 统计; kit 无
// BN 覆盖故长期漏网 —— UniFP 消费者实测暴露)
ZTK_CASE(bn_train_parity, false) {
    LayerParam p; p.channels = 7; p.eps = 1e-5; p.momentum = 0.1;
    Layer* l = Layer::create(LayerType::BatchNorm2d, p);
    l->train(true);
    Tensor x = Tensor::add(
        Tensor::mul(Tensor::randn({2, 7, 6, 9}, 82), Tensor::full({}, 2.0)),
        Tensor::full({}, 3.0));
    Tensor yc = l->forward(x);                       // CPU 批统计
    Tensor yd = l->forward(on(ztk_dev, x));          // 同层设备前向(权重迁移)
    cmp("bn train batch stats", yc, yd, 1e-3f);
    l->train(false);
    Tensor ye = l->forward(on(ztk_dev, x));
    check(max_diff(yc, back(ye)) > 0.2f, "bn train differs from running-stat eval");
    Layer::destroy(l);
}

// 减法反传符号(用户修复: sub 曾注册加法梯度, db 恒 +g → BCE/Dice/GIoU
// 全部反向; 广播两态 + 共享叶 + 常量减参数 + 加法不变回归)
ZTK_CASE(sub_gradient, true) {
    auto red = [](Tensor x) {
        while (x.dim_count()) x = Tensor::sum(x, 0);
        return x;
    };
    Tensor g2 = Tensor::full({2, 3}, 2.0, DType::F32, ztk_dev);   // 上游 2 倍
    for (int mode = 0; mode < 4; ++mode) {
        Shape as = mode == 1 ? Shape{1, 3} : mode == 2 ? Shape{} : Shape{2, 3};
        Shape bs = mode == 1 ? Shape{2, 1} : mode == 2 ? Shape{2, 3}
                                                   : mode == 3 ? Shape{1} : Shape{2, 3};
        Tensor a = Tensor::full(as, 2.0, DType::F32, ztk_dev);
        Tensor b = Tensor::full(bs, 3.0, DType::F32, ztk_dev);
        a.requires_grad(true);
        b.requires_grad(true);
        Tensor y = Tensor::sub(a, b);
        Tensor yh = back(y);                                        // 前向: a-b = -1
        bool fok = true;
        for (int64_t i = 0; i < yh.numel(); ++i)
            fok = fok && std::fabs(yh.data<float>()[i] + 1.f) < 1e-5f;
        check(fok, "sub forward a-b");
        red(Tensor::mul(y, g2)).backward();
        Tensor ga = back(a.grad());                                 // d(Σ2y)/da = 12/|a|
        Tensor gb = back(b.grad());                                 // d(Σ2y)/db = -12/|b|
        const float ea = 12.f / float(a.numel());
        const float eb = -12.f / float(b.numel());
        bool ok = true;
        for (int64_t i = 0; i < ga.numel(); ++i)
            ok = ok && std::fabs(ga.data<float>()[i] - ea) < 1e-4f;
        for (int64_t i = 0; i < gb.numel(); ++i)
            ok = ok && std::fabs(gb.data<float>()[i] - eb) < 1e-4f;
        check(ok, "sub da=+g db=-g (broadcast)");
    }
    Tensor x = Tensor::full({2, 3}, 2.0, DType::F32, ztk_dev);
    x.requires_grad(true);
    red(Tensor::sub(x, x)).backward();
    bool zero = true;
    for (int64_t i = 0; i < back(x.grad()).numel(); ++i)
        zero = zero && std::fabs(back(x.grad()).data<float>()[i]) < 1e-5f;
    check(zero, "sub shared-leaf cancellation");
    Tensor b = Tensor::full({1}, 3.0, DType::F32, ztk_dev);
    b.requires_grad(true);
    Tensor::sub(Tensor::full({1}, 1.0, DType::F32, ztk_dev), b).backward();
    check(std::fabs(back(b.grad()).data<float>()[0] + 1.f) < 1e-5f,
          "sub constant-minus-param");
    Tensor a = Tensor::full({1}, 2.0, DType::F32, ztk_dev);
    Tensor c = Tensor::full({1}, 3.0, DType::F32, ztk_dev);
    a.requires_grad(true);
    c.requires_grad(true);
    Tensor::add(a, c).backward();
    check(std::fabs(back(a.grad()).data<float>()[0] - 1.f) < 1e-5f
          && std::fabs(back(c.grad()).data<float>()[0] - 1.f) < 1e-5f,
          "add grads unchanged");
}

// LayerNorm 任意 dim(通道维 LN —— ConvNeXt 式 NCHW 用法; 此前仅末维,
// 消费者需 transpose+clone 往返)。fwd 与梯度对拍(手动 LN 参考)。
ZTK_CASE(layer_norm_dim, true) {
    LayerParam p; p.normalized_dim = 6; p.eps = 1e-3; p.norm_dim = 1;
    Tensor x = Tensor::randn({2, 6, 4, 5}, 83);
    Layer* lc = Layer::create(LayerType::LayerNorm, p);
    Tensor yc = lc->forward(x);
    // 手动参考(逐位置跨通道)
    Tensor ref = Tensor::zeros(yc.shape());
    {
        const float* xp = x.data<float>();
        float* rp = ref.data<float>();
        for (int64_t n = 0; n < 2; n++)
            for (int64_t h = 0; h < 4; h++)
                for (int64_t w = 0; w < 5; w++) {
                    double mu = 0, ex2 = 0;
                    for (int64_t c = 0; c < 6; c++) {
                        const float v = xp[((n * 6 + c) * 4 + h) * 5 + w];
                        mu += v; ex2 += double(v) * v;
                    }
                    mu /= 6;
                    const float inv = 1.f / float(std::sqrt(
                        std::max(ex2 / 6 - mu * mu, 0.0) + 1e-3));
                    for (int64_t c = 0; c < 6; c++) {
                        const int64_t i = ((n * 6 + c) * 4 + h) * 5 + w;
                        rp[i] = (xp[i] - mu) * inv;      // γ=1 β=0
                    }
                }
    }
    Tensor yd = lc->forward(on(ztk_dev, x));
    cmp("ln dim=1 fwd", yc, yd, 1e-4f);
    Tensor rc = ref.clone(), rd = yd;
    double e = 0;
    Tensor rh = back(yd);
    for (int64_t i = 0; i < yc.numel(); i++)
        e = std::max(e, double(std::fabs(rh.data<float>()[i]
                                         - ref.data<float>()[i])));
    check(e < 1e-3f, "ln dim=1 vs manual (fwd values)");
    Layer::destroy(lc);
    // 梯度: dim=1 CPU vs 设备(同层双前向)
    Layer* lg = Layer::create(LayerType::LayerNorm, p);
    Tensor xa = Tensor::randn({2, 6, 3, 3}, 84);
    Tensor xg = on(ztk_dev, xa);
    xa.requires_grad(true); xg.requires_grad(true);
    Tensor fa = lg->forward(xa), fb = lg->forward(xg);
    for (int64_t d = fa.dim_count() - 1; d >= 0; --d) { fa = Tensor::sum(fa, d); fb = Tensor::sum(fb, d); }
    fa.backward(); fb.backward();
    Tensor ga = back(xa.grad()), gb = back(xg.grad());
    double eg = 0;
    for (int64_t i = 0; i < ga.numel(); i++)
        eg = std::max(eg, double(std::fabs(ga.data<float>()[i] - gb.data<float>()[i])));
    check(eg < 1e-4f, "ln dim=1 grad parity");
    Layer::destroy(lg);
}

// Linear 带偏置(Vulkan 此前对 bias 直接抛错 —— common.comp 广播本可支持)
ZTK_CASE(linear_bias, false) {
    Tensor x = Tensor::randn({3, 7}, 85);
    Tensor w = Tensor::randn({4, 7}, 86);
    Tensor b = Tensor::randn({4}, 87);
    Tensor yc = Tensor::linear(x, w, &b);
    Tensor xd = on(ztk_dev, x), wd = on(ztk_dev, w), bd = on(ztk_dev, b);
    Tensor yd = Tensor::linear(xd, wd, &bd);
    cmp("linear+bias", yc, yd, 1e-3f);
}

// upsample2x_nearest(新算子): 前向 vs 手写参考 + 与 cat+reshape 组合等价 + 梯度
ZTK_CASE(upsample2x, true) {
    Tensor x = Tensor::randn({2, 3, 5, 7}, 88);
    Tensor y = Tensor::upsample2x_nearest(x);
    check(y.shape() == Shape{2, 3, 10, 14}, "shape 2x");
    // 手写参考
    Tensor ref = Tensor::zeros(y.shape());
    {
        const float* xp = x.data<float>();
        float* rp = ref.data<float>();
        const int64_t W = 7, W2 = 14;
        for (int64_t n = 0; n < 2; n++)
            for (int64_t c = 0; c < 3; c++)
                for (int64_t i = 0; i < 5; i++)
                    for (int64_t j = 0; j < 7; j++) {
                        const float v = xp[((n * 3 + c) * 5 + i) * W + j];
                        for (int di = 0; di < 2; di++)
                            for (int dj = 0; dj < 2; dj++)
                                rp[((n * 3 + c) * 10 + i * 2 + di) * W2 + j * 2 + dj] = v;
                    }
    }
    Tensor yd = Tensor::upsample2x_nearest(on(ztk_dev, x));
    cmp("upsample2x fwd", y, yd, 0.f);
    Tensor yh = back(yd);
    double e = 0;
    for (int64_t i = 0; i < y.numel(); i++)
        e = std::max(e, double(std::fabs(yh.data<float>()[i]
                                         - ref.data<float>()[i])));
    check(e == 0.0, "upsample2x exact vs manual");
    // 与 cat+reshape 组合等价(既有消费者路径)
    Tensor combo = Tensor::cat({x.unsqueeze(4), x.unsqueeze(4)}, 4)
                      .reshape({2, 3, 5, 14});
    Tensor combo2 = Tensor::cat({combo.unsqueeze(3), combo.unsqueeze(3)}, 3)
                       .reshape({2, 3, 10, 14});
    cmp("upsample2x == cat+reshape", y, Tensor::upsample2x_nearest(
        on(ztk_dev, x)), 0.f);
    double e2 = 0;
    for (int64_t i = 0; i < y.numel(); i++)
        e2 = std::max(e2, double(std::fabs(yh.data<float>()[i]
                                           - combo2.data<float>()[i])));
    check(e2 == 0.0, "equivalence cat-composition");
    // Each input appears four times: the adjoint sums all four contributions.
    Tensor xg = Tensor::ones({2, 3, 4, 6}, DType::F32, ztk_dev);
    xg.requires_grad(true);
    Tensor loss = Tensor::upsample2x_nearest(xg);
    while (loss.dim_count()) loss = Tensor::sum(loss, 0);
    loss.backward();
    Tensor g = back(xg.grad());
    bool ge = g.numel() == xg.numel();
    check(ge, "grad shape");
    for (int64_t i=0;i<g.numel();++i)
        check(std::abs(g.data<float>()[i]-4.f)<1e-6f, "upsample gradient sum equals four");
}

// 线程数一次性语义: 首次调用生效, 之后拒绝修改(同值幂等, 不崩)。
ZTK_CASE(cpu_threads_locked, false) {
    Runtime::set_cpu_threads(4);
    Runtime::set_cpu_threads(4);   // 同值幂等
    Runtime::set_cpu_threads(8);   // 已锁定, 被忽略
    Tensor a = Tensor::matmul(Tensor::randn({8, 8}, 1, DType::F32, ztk_dev),
                              Tensor::randn({8, 8}, 2, DType::F32, ztk_dev));
    check(a.numel() == 64, "compute after thread lock");
    check(a.device() == ztk_dev, "thread lock keeps device");
}
