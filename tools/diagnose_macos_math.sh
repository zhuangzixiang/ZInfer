#!/usr/bin/env bash
# Isolate CPU reference errors from Metal errors; diagnostic controls are not fixes.
set -Eeuo pipefail
[[ $(uname -s) == Darwin ]] || { echo 'Requires macOS'; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
run_dir=${1:?Usage: diagnose_macos_math.sh existing_metal_regression_directory}
run_dir=$(cd "$run_dir" && pwd)
exe="$run_dir/znn/ztestkit/ztestkit"
test -x "$exe"
out="$run_dir/math-diagnosis-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
omp=$(brew --prefix libomp)
export DYLD_LIBRARY_PATH="$run_dir/znn:$omp/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
if [[ -n ${METAL_CPU_DEPS_DIR:-} ]]; then
  export ZNN_ONEDNN_LIBRARY="$METAL_CPU_DEPS_DIR/install/lib/libdnnl.3.dylib"
elif [[ -f "$run_dir/cpu-deps/install/lib/libdnnl.3.dylib" ]]; then
  export ZNN_ONEDNN_LIBRARY="$run_dir/cpu-deps/install/lib/libdnnl.3.dylib"
else
  : "${ZNN_ONEDNN_LIBRARY:?Set ZNN_ONEDNN_LIBRARY to the library used by the failed run}"
fi
test -f "$ZNN_ONEDNN_LIBRARY"
export ZNN_ONEDNN_DIAGNOSTICS=1 ZNN_STRICT_NATIVE=1 OMP_NUM_THREADS=8
unset ZNN_NO_ONEDNN ZNN_METAL_PROFILE ZNN_METAL_EAGER ZNN_METAL_POOL_MB ZNN_METAL_DIRECT_CONV
unset ZNN_FORCE_REF ONEDNN_VERBOSE DNNL_VERBOSE
{
  sw_vers
  file "$ZNN_ONEDNN_LIBRARY"
  otool -L "$ZNN_ONEDNN_LIBRARY"
  shasum -a 256 "$ZNN_ONEDNN_LIBRARY" "$run_dir/znn/libznn.dylib" "$exe"
} > "$out/environment.txt" 2>&1
# Rebuild only ZNN/testkit to include independent mathematical oracles.
cmake --build "$run_dir/znn" --parallel "${METAL_BUILD_JOBS:-$(sysctl -n hw.logicalcpu)}" --target znn ztestkit 2>&1 | tee "$out/build.log"
shasum -a 256 "$run_dir/znn/libznn.dylib" "$exe" > "$out/rebuilt.sha256"
run_case() {
  local name=$1; shift
  local code=0
  "$@" > "$out/$name.log" 2>&1 || code=$?
  printf '%s exit=%s\n' "$name" "$code" | tee -a "$out/summary.txt"
  grep -E 'ORACLE|FAIL|ALL GREEN|\[znn oneDNN\]' "$out/$name.log" || true
}
run_case baseline env ONEDNN_VERBOSE=1 "$exe"
run_case cpu_math_reference env ZNN_NO_ONEDNN=eltwise,softmax "$exe"
run_case metal_without_pool env ZNN_METAL_POOL_MB=0 "$exe"
run_case both_controls env ZNN_NO_ONEDNN=eltwise,softmax ZNN_METAL_POOL_MB=0 "$exe"
echo "Diagnostic results (not acceptance): $out"
