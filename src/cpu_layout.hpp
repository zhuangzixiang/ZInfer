#pragma once
#include "znn_internal.hpp"
#include "operator.hpp"

namespace znn {
// Private CPU inference representation. Logical shape/strides remain NCHW.
// Storage owns the tag, so aliases share materialization and writable data().
// No public pointer ever points at NHWC; views materialize before aliasing.
struct CpuLayout {
    // A consumer holds these locks until its kernel finishes. Another reader
    // may request public NCHW data concurrently; it must not recycle the NHWC
    // buffer while this consumer still uses it. Locks are ordered and recursive
    // because normalization/fallback can dispatch nested operators.
    struct Guard {
        explicit Guard(Span<const Tensor*> inputs);
        std::vector<std::unique_lock<std::recursive_mutex>> locks;
    };
    static bool enabled();
    static size_t materializations();
    static bool has(const Tensor& t);
    static float* read(const Tensor& t);
    static float* write(Tensor& t);
    static bool depthwise(const Tensor& x,const Tensor& w,Tensor& y,const Conv2dOptions& o);
    static bool propagate(const char* op, Span<const Tensor*> in, Tensor& out, const void* options);
};
}
