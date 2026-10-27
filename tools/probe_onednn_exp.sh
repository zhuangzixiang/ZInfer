#!/usr/bin/env bash
set -Eeuo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
deps=${1:?Usage: probe_onednn_exp.sh cpu-deps-directory}
deps=$(cd "$deps" && pwd)
out="$root/build/onednn-exp-probe-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
xcrun clang++ -std=c++17 -O2 -I "$root/third_party/onednn/include" \
  "$root/tools/probe_onednn_exp.cpp" -o "$out/probe"
lib="$deps/install/lib/libdnnl.3.dylib"
shasum -a 256 "$lib" > "$out/library.sha256"
cp "$deps/oneDNN-3.13.4/src/cpu/aarch64/injectors/jit_uni_eltwise_injector.cpp" "$out/injector.cpp"
cp "$deps/oneDNN-3.13.4/src/cpu/aarch64/injectors/jit_uni_eltwise_injector.hpp" "$out/injector.hpp"
cd "$out"
code=0
ONEDNN_JIT_DUMP=1 ONEDNN_VERBOSE=1 OMP_NUM_THREADS=1 ./probe "$lib" > result.log 2>&1 || code=$?
printf 'exit=%s\n' "$code" > STATUS.txt
cat result.log
echo "Results: $out (standalone oneDNN; no ZNN/Metal; exit=$code)"
