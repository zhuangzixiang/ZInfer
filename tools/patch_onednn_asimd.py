"""Fix oneDNN 3.13.4 AArch64 math and Apple SDK type-name compatibility."""
from pathlib import Path
import hashlib
import sys

root = Path(sys.argv[1])
source = root / "src/cpu/aarch64/injectors/jit_uni_eltwise_injector.cpp"
data = source.read_bytes()
text = data.decode("utf-8")
start = text.index("void jit_uni_eltwise_injector_t<asimd>::exp_compute_vector_fwd(")
end = text.index("\ntemplate <>", start)
body = text[start:end]
old = "const auto &t_tmp = vmm_tmp;"
new = "const auto &t_tmp = z_tmp; // ZNN: use allocated/preserved scratch register"
if body.count(old) == 1:
    assign_start = text.index("void jit_uni_eltwise_injector_t<isa>::assign_regs()")
    assign_end = text.index("\ntemplate <", assign_start)
    assignment = text[assign_start:assign_end]
    if "z_tmp = TRegS(" not in assignment or "vmm_tmp =" in assignment:
        raise SystemExit("Unexpected register allocator: manual review required")
    text = text[:start] + body.replace(old, new) + text[end:]
    source.write_bytes(text.encode("utf-8"))
    print("Applied oneDNN ASIMD exp register fix")
elif body.count(new) == 1 and old not in body:
    print("oneDNN ASIMD exp register fix already applied")
else:
    raise SystemExit("Unexpected oneDNN source: refusing an unverified patch")
print("Patched source SHA256:", hashlib.sha256(source.read_bytes()).hexdigest())

# A multimap find may return any equivalent entry. Indexed polynomial constants
# must start at the FIRST entry. The Mac JIT dump read c2 in place of c0.
header = source.with_suffix(".hpp")
text = header.read_text(encoding="utf-8")
old_lookup = "entry_map_.find(key)"
new_lookup = "entry_map_.lower_bound(key)"
if text.count(old_lookup) == 2 and new_lookup not in text:
    text = text.replace(old_lookup, new_lookup)
    text = text.replace("assert(it != entry_map_.end());",
                        "assert(it != entry_map_.end() && it->first == key);")
    header.write_bytes(text.encode("utf-8"))
    print("Applied AArch64 constant-table first-entry fix (table_off + table_val)")
elif old_lookup not in text and text.count(new_lookup) == 2:
    print("AArch64 constant-table first-entry fix already applied")
else:
    raise SystemExit("Unexpected constant-table lookup source; manual review required")
print("Patched header SHA256:", hashlib.sha256(header.read_bytes()).hexdigest())

# Accelerate includes arm_bf16.h on newer Apple SDKs, defining a global
# bfloat16_t. The public GEMM definitions use a namespace directive at global
# scope, so their unqualified type becomes ambiguous. Keep oneDNN's own type
# explicitly, including the threadpool API even when building with OpenMP.
gemm = root / "src/common/gemm.cpp"
text = gemm.read_text(encoding="utf-8")
old_type = "const bfloat16_t *"
new_type = "const dnnl::impl::bfloat16_t *"
if text.count(old_type) == 4 and new_type not in text:
    text = text.replace(old_type, new_type)
    gemm.write_bytes(text.encode("utf-8"))
    print("Applied Apple SDK BF16 type qualification (GEMM + threadpool GEMM)")
elif old_type not in text and text.count(new_type) == 4:
    print("Apple SDK BF16 type qualification already applied")
else:
    raise SystemExit("Unexpected GEMM BF16 declarations; manual review required")
print("Patched GEMM SHA256:", hashlib.sha256(gemm.read_bytes()).hexdigest())
