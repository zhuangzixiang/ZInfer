#pragma once
// Included inside metal_backend::device; shares the existing command queue/pool.
namespace {
struct GraphJob {MBuf x,w,y;GraphConvShape s;};
std::unique_ptr<GraphJob> graphPending;

void execute_graph(const GraphJob& job,MBuf gamma={},MBuf beta={},MBuf output={},float eps=0,bool silu=false,
                   MBuf bias={},int act=0) {
    @autoreleasepool {
    const auto& s=job.s;const bool norm=output.buf!=nil;
    const bool ep=bias.buf!=nil;   // 卷积契约尾声: 偏置+激活入图
    // Offset slices are graph operations, never host copies or stale weight snapshots.
    using Key=std::array<uint64_t,24>;
    uint32_t epsBits=0;std::memcpy(&epsBits,&eps,sizeof(eps));
    const Key key={uint64_t(s.n),uint64_t(s.c),uint64_t(s.h),uint64_t(s.w),uint64_t(s.o),
        uint64_t(s.kh),uint64_t(s.kw),uint64_t(s.ho),uint64_t(s.wo),uint64_t(s.sh),uint64_t(s.sw),
        uint64_t(s.ph),uint64_t(s.pw),uint64_t(s.dh),uint64_t(s.dw),uint64_t(s.g),
        job.x.off,job.w.off,gamma.off,beta.off,uint64_t(norm)|(uint64_t(silu)<<1),epsBits,
        bias.off,uint64_t(ep)|(uint64_t(act)<<1)};
    struct Plan {Key key;MPSGraph* graph;MPSGraphTensor *x,*w,*raw,*gamma,*beta,*result,*bias;};
    static std::list<Plan> cache;
    auto it=std::find_if(cache.begin(),cache.end(),[&](const Plan& p){return p.key==key;});
    if(it!=cache.end())cache.splice(cache.begin(),cache,it);
    else {
        Plan p{};p.key=key;p.graph=[MPSGraph new];p.graph.options=MPSGraphOptionsNone;
        auto placeholder=[&](NSArray<NSNumber*>* shape,uint64_t offset,MPSGraphTensor* __strong& feed) {
            uint64_t count=1;for(NSNumber* d in shape)count*=d.unsignedLongLongValue;
            feed=[p.graph placeholderWithShape:@[@(count+offset/4)] dataType:MPSDataTypeFloat32 name:nil];
            auto t=feed;
            if(offset)t=[p.graph sliceTensor:t dimension:0 start:offset/4 length:count name:nil];
            return [p.graph reshapeTensor:t withShape:shape name:nil];
        };
        auto x=placeholder(@[@(s.n),@(s.c),@(s.h),@(s.w)],job.x.off,p.x);
        auto w=placeholder(@[@(s.o),@(s.c/s.g),@(s.kh),@(s.kw)],job.w.off,p.w);
        // NCHW boundary only; convolution and normalization share NHWC inside the graph.
        x=[p.graph transposeTensor:x permutation:@[@0,@2,@3,@1] name:nil];
        auto d=[MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:s.sw strideInY:s.sh
            dilationRateInX:s.dw dilationRateInY:s.dh groups:s.g
            paddingLeft:s.pw paddingRight:s.pw paddingTop:s.ph paddingBottom:s.ph
            paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNHWC
            weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        auto conv=[p.graph convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil];
        if(ep) {
            auto bt=placeholder(@[@(s.o)],bias.off,p.bias);
            auto b4=[p.graph reshapeTensor:bt withShape:@[@1,@1,@1,@(s.o)] name:nil];
            conv=[p.graph additionWithPrimaryTensor:conv secondaryTensor:b4 name:nil];
        }
        if(act==1)conv=[p.graph reLUWithTensor:conv name:nil];
        else if(act==2)conv=[p.graph multiplicationWithPrimaryTensor:conv
            secondaryTensor:[p.graph sigmoidWithTensor:conv name:nil] name:nil];
        p.raw=[p.graph transposeTensor:conv permutation:@[@0,@3,@1,@2] name:nil];
        if(norm) {
            auto g=placeholder(@[@1,@1,@1,@(s.o)],gamma.off,p.gamma);
            auto b=placeholder(@[@1,@1,@1,@(s.o)],beta.off,p.beta);
            auto mean=[p.graph meanOfTensor:conv axes:@[@3] name:nil];
            auto variance=[p.graph varianceOfTensor:conv meanTensor:mean axes:@[@3] name:nil];
            auto value=[p.graph normalizationWithTensor:conv meanTensor:mean varianceTensor:variance
                gammaTensor:g betaTensor:b epsilon:eps name:nil];
            if(silu)value=[p.graph multiplicationWithPrimaryTensor:value
                secondaryTensor:[p.graph sigmoidWithTensor:value name:nil] name:nil];
            p.result=[p.graph transposeTensor:value permutation:@[@0,@3,@1,@2] name:nil];
        }
        cache.push_front(p);if(cache.size()>128)cache.pop_back();
    }
    auto& p=cache.front();
    auto bind=[](MBuf b,MPSGraphTensor* tensor) {
        uint64_t count=1;for(NSNumber* d in tensor.shape)count*=d.unsignedLongLongValue;
        if(!b.buf || count*4>b.buf.length || b.off%4)throw std::runtime_error("znn MPSGraph: invalid buffer extent");
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:b.buf shape:tensor.shape dataType:MPSDataTypeFloat32];
    };
    if(job.y.off || (norm&&output.off))throw std::runtime_error("znn MPSGraph: output must have zero offset");
    auto feeds=[NSMutableDictionary dictionaryWithDictionary:@{p.x:bind(job.x,p.x),p.w:bind(job.w,p.w)}];
    // Preserve the observable convolution result even when the next operator is fused.
    auto results=[NSMutableDictionary dictionaryWithDictionary:@{p.raw:bind(job.y,p.raw)}];
    if(ep)feeds[p.bias]=bind(bias,p.bias);
    if(norm){feeds[p.gamma]=bind(gamma,p.gamma);feeds[p.beta]=bind(beta,p.beta);results[p.result]=bind(output,p.result);}
    auto cb=begin_pending();if(profiling())cb.label=norm?@"mpsgraph_conv_norm":@"mpsgraph_conv";
    // Keep an evicted plan alive until its encoded commands complete.
    MPSGraph* retainedGraph=p.graph;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>){(void)retainedGraph.options;}];
    [p.graph encodeToCommandBuffer:cb feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:nil];
    finish_encoding();
    }
}
}
void drain_graph_conv() {
    if(!graphPending)return;
    auto job=std::move(graphPending);execute_graph(*job);
}
void graph_conv(MBuf x,MBuf w,MBuf y,const GraphConvShape& s,bool defer,
                MBuf bias,int act) {
    // Reserve the current lifetime generation before allowing any buffer to be released.
    begin_pending();
    note_graph_engine();   // 同帧黏性: 后续 dense 卷积改道 graph, 免引擎交错
    GraphJob job{x,w,y,s};
    if(defer)graphPending=std::make_unique<GraphJob>(job);
    else execute_graph(job,{},{},{},0,false,bias,act);
}
bool graph_norm(MBuf x,MBuf gamma,MBuf beta,MBuf y,int n,int c,int h,int w,float eps,bool silu) {
    if(!graphPending || graphPending->y.buf!=x.buf || graphPending->y.off!=x.off)return false;
    const auto& s=graphPending->s;
    if(s.n!=n || s.o!=c || s.ho!=h || s.wo!=w)return false;
    auto job=std::move(graphPending);execute_graph(*job,gamma,beta,y,eps,silu);return true;
}
