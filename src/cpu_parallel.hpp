#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace znn {
// Per-region budget: respect the caller's OpenMP cap and avoid nested teams.
// ZNN_CPU_GRAIN=0 is the fixed-thread comparison; default is work per worker.
inline int cpu_workers(int64_t work, int64_t tasks) {
#ifdef _OPENMP
    if(omp_in_parallel())return 1;
    const char* value=std::getenv("ZNN_CPU_GRAIN");
#if defined(__aarch64__) || defined(_M_ARM64)
    constexpr int64_t default_grain=32768;
#else
    constexpr int64_t default_grain=0;
#endif
    const int64_t grain=value?std::max<int64_t>(0,std::atoll(value)):default_grain;
    const int64_t wanted=grain?std::max<int64_t>(1,work/grain):omp_get_max_threads();
    return int(std::max<int64_t>(1,std::min<int64_t>(omp_get_max_threads(),std::min(tasks,wanted))));
#else
    (void)work;(void)tasks;return 1;
#endif
}
}
