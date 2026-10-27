#pragma once
#include <cstddef>

namespace znn {
// Shared by CPU tensors and oneDNN scratch. Only dead allocations enter the
// pool; live tensors/aliases are never evicted. All blocks are 64-byte aligned.
void* cpu_acquire(size_t bytes);
void cpu_release(void* ptr, size_t bytes) noexcept;
}
