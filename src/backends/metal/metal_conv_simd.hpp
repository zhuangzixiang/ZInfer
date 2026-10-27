#pragma once
// FP32 implicit GEMM: only a 32x8 / 8x32 shared tile, never global im2col.
static const char* kMslConvSimd = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Pc {int n,c,h,w,o,kh,kw,ho,wo,sh,sw,ph,pw,dh,dw,g,bias,act;};
kernel void conv_simd(device const float* x [[buffer(0)]],device const float* wt [[buffer(1)]],
 device const float* bias [[buffer(2)]],device float* y [[buffer(3)]],constant Pc& p [[buffer(8)]],
 uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]]) {
 int cg=p.c/p.g,og=p.o/p.g,K=cg*p.kh*p.kw,S=p.ho*p.wo;
 int batch=int(group.z)/p.g,g=int(group.z)%p.g;
 int row=int(group.y)*32,col=int(group.x)*32;
 threadgroup float aa[32*8],bb[8*32],result[32*32];
 auto c00=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c01=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c10=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c11=make_filled_simdgroup_matrix<float,8,8>(0.f);
 int mr=int(sg/2)*16,mc=int(sg%2)*16;
 for(int k=0;k<K;k+=8) {
   for(int z=int(tid);z<256;z+=128) {
     int r=row+z/8,ka=k+z%8;
     aa[z]=(r<og&&ka<K)?wt[(g*og+r)*K+ka]:0.f;
     int kb=k+z/32,pos=col+z%32;float value=0;
     if(kb<K&&pos<S) {
       int ch=g*cg+kb/(p.kh*p.kw),rem=kb%(p.kh*p.kw);
       int ih=(pos/p.wo)*p.sh-p.ph+(rem/p.kw)*p.dh;
       int iw=(pos%p.wo)*p.sw-p.pw+(rem%p.kw)*p.dw;
       if(ih>=0&&ih<p.h&&iw>=0&&iw<p.w)value=x[((batch*p.c+ch)*p.h+ih)*p.w+iw];
     }
     bb[z]=value;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   simdgroup_float8x8 a0,a1,b0,b1;
   simdgroup_load(a0,aa+mr*8,8);simdgroup_load(a1,aa+(mr+8)*8,8);
   simdgroup_load(b0,bb+mc,32);simdgroup_load(b1,bb+mc+8,32);
   simdgroup_multiply_accumulate(c00,a0,b0,c00);simdgroup_multiply_accumulate(c01,a0,b1,c01);
   simdgroup_multiply_accumulate(c10,a1,b0,c10);simdgroup_multiply_accumulate(c11,a1,b1,c11);
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 simdgroup_store(c00,result+mr*32+mc,32);simdgroup_store(c01,result+mr*32+mc+8,32);
 simdgroup_store(c10,result+(mr+8)*32+mc,32);simdgroup_store(c11,result+(mr+8)*32+mc+8,32);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(int z=int(tid);z<1024;z+=128) {
   int r=row+z/32,pos=col+z%32;
   if(r<og&&pos<S) {
     float value=result[z]+(p.bias?bias[g*og+r]:0.f);
     if(p.act)value=value/(1.f+exp(-value));
     y[(batch*p.o+g*og+r)*S+pos]=value;
   }
 }
}
// Eight output channels: one SIMD group, four spatial fragments, no discarded rows.
kernel void conv_simd_narrow(device const float* x [[buffer(0)]],device const float* wt [[buffer(1)]],
 device const float* bias [[buffer(2)]],device float* y [[buffer(3)]],constant Pc& p [[buffer(8)]],
 uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
 int cg=p.c/p.g,og=p.o/p.g,K=cg*p.kh*p.kw,S=p.ho*p.wo;
 int batch=int(group.z)/p.g,g=int(group.z)%p.g,row=int(group.y)*8,col=int(group.x)*32;
 threadgroup float aa[8*8],bb[8*32],result[8*32];
 auto c0=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c1=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c2=make_filled_simdgroup_matrix<float,8,8>(0.f);
 auto c3=make_filled_simdgroup_matrix<float,8,8>(0.f);
 for(int k=0;k<K;k+=8) {
   for(int z=int(tid);z<64;z+=32) {
     int r=row+z/8,ka=k+z%8;
     aa[z]=(r<og&&ka<K)?wt[(g*og+r)*K+ka]:0.f;
   }
   for(int z=int(tid);z<256;z+=32) {
     int kb=k+z/32,pos=col+z%32;float value=0.f;
     if(kb<K&&pos<S) {
       int ch=g*cg+kb/(p.kh*p.kw),rem=kb%(p.kh*p.kw);
       int ih=(pos/p.wo)*p.sh-p.ph+(rem/p.kw)*p.dh;
       int iw=(pos%p.wo)*p.sw-p.pw+(rem%p.kw)*p.dw;
       if(ih>=0&&ih<p.h&&iw>=0&&iw<p.w)value=x[((batch*p.c+ch)*p.h+ih)*p.w+iw];
     }
     bb[z]=value;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   simdgroup_float8x8 a,b0,b1,b2,b3;
   simdgroup_load(a,aa,8);
   simdgroup_load(b0,bb,32);simdgroup_load(b1,bb+8,32);
   simdgroup_load(b2,bb+16,32);simdgroup_load(b3,bb+24,32);
   simdgroup_multiply_accumulate(c0,a,b0,c0);simdgroup_multiply_accumulate(c1,a,b1,c1);
   simdgroup_multiply_accumulate(c2,a,b2,c2);simdgroup_multiply_accumulate(c3,a,b3,c3);
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 simdgroup_store(c0,result,32);simdgroup_store(c1,result+8,32);
 simdgroup_store(c2,result+16,32);simdgroup_store(c3,result+24,32);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(int z=int(tid);z<256;z+=32) {
   int r=row+z/32,pos=col+z%32;
   if(r<og&&pos<S) {
     float value=result[z]+(p.bias?bias[g*og+r]:0.f);
     if(p.act)value=value/(1.f+exp(-value));
     y[(batch*p.o+g*og+r)*S+pos]=value;
   }
 }
}
)MSL";
