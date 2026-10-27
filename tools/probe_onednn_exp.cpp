// Standalone oneDNN probe: no ZNN linkage, explicit library, scalar oracle and JIT dump.
#include <dnnl.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if(argc!=2){std::fprintf(stderr,"usage: probe library.dylib\n");return 2;}
    void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){std::fprintf(stderr,"%s\n",dlerror());return 2;}
#define LOAD(n) auto n##_fn=reinterpret_cast<decltype(&n)>(dlsym(lib,#n)); \
    if(!n##_fn){std::fprintf(stderr,"missing %s\n",#n);return 2;}
    LOAD(dnnl_engine_create) LOAD(dnnl_stream_create)
    LOAD(dnnl_memory_desc_create_with_strides) LOAD(dnnl_memory_create)
    LOAD(dnnl_eltwise_forward_primitive_desc_create) LOAD(dnnl_primitive_create)
    LOAD(dnnl_primitive_execute) LOAD(dnnl_stream_wait)
    LOAD(dnnl_memory_destroy) LOAD(dnnl_memory_desc_destroy)
    LOAD(dnnl_primitive_destroy) LOAD(dnnl_primitive_desc_destroy)
    LOAD(dnnl_stream_destroy) LOAD(dnnl_engine_destroy)
    Dl_info info{};
    dladdr(reinterpret_cast<void*>(dnnl_engine_create_fn),&info);
    std::printf("actual_library=%s\n",info.dli_fname);
    auto check=[](dnnl_status_t s){if(s!=dnnl_success)throw std::runtime_error("oneDNN API failure status="+std::to_string(int(s)));};
    dnnl_engine_t engine;dnnl_stream_t stream;
    check(dnnl_engine_create_fn(&engine,dnnl_cpu,0));
    check(dnnl_stream_create_fn(&stream,engine,dnnl_stream_default_flags));
    dnnl_dim_t dims[]={16},strides[]={1};dnnl_memory_desc_t md;
    check(dnnl_memory_desc_create_with_strides_fn(&md,1,dims,dnnl_f32,strides));
    float x[16]={-4,-1.7f,-1,-.3f,0,.2f,.3f,3.9f,4,-.2f,.5f,1,2,3,-2,-3};
    float y[16]={};dnnl_memory_t src,dst;
    check(dnnl_memory_create_fn(&src,md,engine,x));check(dnnl_memory_create_fn(&dst,md,engine,y));
    dnnl_primitive_desc_t pd;dnnl_primitive_t prim;
    check(dnnl_eltwise_forward_primitive_desc_create_fn(&pd,engine,dnnl_forward_inference,
        dnnl_eltwise_exp,md,md,0,0,nullptr));
    check(dnnl_primitive_create_fn(&prim,pd));
    dnnl_exec_arg_t args[]={{DNNL_ARG_SRC,src},{DNNL_ARG_DST,dst}};
    check(dnnl_primitive_execute_fn(prim,stream,2,args));check(dnnl_stream_wait_fn(stream));
    bool pass=true;
    for(int i=0;i<16;++i){double expected=std::exp(double(x[i]));
        bool ok=std::isfinite(y[i]) && std::abs(y[i]-expected)<=1e-5*(1+expected);
        pass &= ok;std::printf("x=%.9g expected=%.9g actual=%.9g %s\n",x[i],expected,y[i],ok?"PASS":"FAIL");}
    dnnl_primitive_destroy_fn(prim);dnnl_primitive_desc_destroy_fn(pd);
    dnnl_memory_destroy_fn(src);dnnl_memory_destroy_fn(dst);dnnl_memory_desc_destroy_fn(md);
    dnnl_stream_destroy_fn(stream);dnnl_engine_destroy_fn(engine);
    return pass?0:1;
}
