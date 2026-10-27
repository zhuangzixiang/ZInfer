// Compile only: validate restored public headers without linking a runtime.
#include <dnnl.h>
#include <dnnl_version.h>
#ifndef DNNL_API
#error "oneDNN generated configuration is missing (forwarding wrapper installed?)"
#endif
static_assert(DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR == 13
              && DNNL_VERSION_PATCH == 4, "Expected pinned oneDNN 3.13.4 headers");
using EngineCount = decltype(&dnnl_engine_get_count);
using PrimitiveCreate = decltype(&dnnl_primitive_create);
using MemoryCreate = decltype(&dnnl_memory_create);
