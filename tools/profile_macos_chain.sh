#!/usr/bin/env bash
# Uses an accepted build and its recorded assets. Baselines and diagnostics are separate processes.
set -Eeuo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
run=$(cd "${1:?Usage: profile_macos_chain.sh accepted_regression_directory}" && pwd)
out="$root/build/mac-chain-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
stage=preflight
log=""
failed() {
  local code=$1
  trap - ERR
  printf 'FAILED: %s (exit=%s)\n' "$stage" "$code" | tee "$out/STATUS.txt" >&2
  if [[ -n "$log" && -f "$log" ]]; then tail -n 40 "$log" >&2; fi
  printf 'Results: %s\n' "$out" >&2
  exit "$code"
}
trap 'failed $?' ERR
step() { stage=$1; log=$2; printf '[%s] %s\n' "$(date +%H:%M:%S)" "$stage"; }
echo "Results: $out"
python3 - "$run/inputs.json" "$out/args.txt" <<'PY'
import json,sys
from pathlib import Path
v=json.loads(Path(sys.argv[1]).read_text())
files=list(v['files'])
w=next(p for p in files if p.endswith('.ufp'))
r=next(p for p in files if p.endswith('.rgb'))
Path(sys.argv[2]).write_text('\n'.join(map(str,[w,r,v['width'],v['height'],v['stride']]))+'\n')
PY
{ IFS= read -r weights; IFS= read -r rgb; IFS= read -r width; IFS= read -r height; IFS= read -r stride; } < "$out/args.txt"
export ZNN_ONEDNN_LIBRARY=${ZNN_ONEDNN_LIBRARY:-"${METAL_CPU_DEPS_DIR:?Set METAL_CPU_DEPS_DIR}/install/lib/libdnnl.3.dylib"}
test -f "$ZNN_ONEDNN_LIBRARY"
export DYLD_LIBRARY_PATH="$run/znn:$(brew --prefix libomp)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
unset ZNN_PROFILE_FILE ZNN_METAL_PROFILE ZNN_NO_ONEDNN ZNN_FORCE_REF ZNN_METAL_EAGER
unset ONEDNN_VERBOSE DNNL_VERBOSE ZNN_METAL_POOL_MB ZNN_METAL_DIRECT_CONV
unset UNIFP_PREPARE_CONV UNIFP_BENCH_RGB_LIST UNIFP_BENCH_FRAMES_CSV
unset ZNN_METAL_GRAPH ZNN_CPU_DEPTHWISE_TILE
unset ZNN_CPU_DEPTHWISE_OFF ZNN_CPU_DEPTHWISE_NATIVE ZNN_METAL_NARROW_OFF ZNN_METAL_MPS ZNN_METAL_MPS_CONV ZNN_METAL_CONV ZNN_METAL_FUSION
export VECLIB_MAXIMUM_THREADS=1
export ZNN_CPU_GRAIN=32768
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
export ZNN_STRICT_NATIVE=1 ZNN_ONEDNN_DIAGNOSTICS=1
{ printenv | grep -E '^(OMP_|ZNN_CPU_|VECLIB_|METAL_CPU_DEPS_DIR=|ZNN_ONEDNN_LIBRARY=)' || true; } > "$out/thread_environment.txt"
step build "$out/build.log"
cmake --build "$run/znn" --parallel "$(sysctl -n hw.logicalcpu)" --target znn ztestkit > "$out/build.log" 2>&1
step framework_tests "$out/tests.log"
"$run/znn/ztestkit/ztestkit" > "$out/tests.log" 2>&1
grep -q 'ZTESTKIT ALL GREEN' "$out/tests.log"
# UniFP copies libznn beside its binaries: refresh it as well.
cp "$run/znn/libznn.dylib" "$run/unifp/libznn.dylib"
bench="$run/unifp/unifp_bench"
for size in 640 320; do
  if [[ $size == 640 ]]; then export ZNN_CPU_GRAIN=32768; else export ZNN_CPU_GRAIN=0; fi
  echo "size=$size grain=$ZNN_CPU_GRAIN blas_limit=$VECLIB_MAXIMUM_THREADS" >> "$out/thread_environment.txt"
  for threads in 1 4 8; do
    for prepared in 0 1; do
      dir="$out/$size/cpu-t$threads-p$prepared"; mkdir -p "$dir"
      step "CPU $size threads=$threads prepared=$prepared benchmark" "$dir/benchmark.log"
      OMP_NUM_THREADS=$threads UNIFP_PREPARE_CONV=$prepared UNIFP_BENCH_FRAMES_CSV="$dir/frames.csv" \
        "$bench" "$weights" cpu "$size" 100 "$rgb" "$width" "$height" "$stride" FP32 "$dir/output" > "$dir/benchmark.log" 2>&1
      step "CPU $size threads=$threads prepared=$prepared diagnostic" "$dir/diagnostic.log"
      OMP_NUM_THREADS=$threads UNIFP_PREPARE_CONV=$prepared ZNN_PROFILE_FILE="$dir/operators.csv" ONEDNN_VERBOSE=1 \
        "$bench" "$weights" cpu "$size" 3 "$rgb" "$width" "$height" "$stride" FP32 > "$dir/diagnostic.log" 2>&1
      test -s "$dir/operators.csv.events.csv"
      step "CPU $size threads=$threads prepared=$prepared parity" "$dir/parity.log"
      python3 "$root/tools/compare_model_outputs.py" "$run/$size/cpu" "$dir/output" "$dir/parity.json" > "$dir/parity.log"
    done
  done
  dir="$out/$size/metal"; mkdir -p "$dir"
  step "Metal $size benchmark" "$dir/benchmark.log"
  OMP_NUM_THREADS=8 UNIFP_BENCH_FRAMES_CSV="$dir/frames.csv" \
    "$bench" "$weights" metal "$size" 300 "$rgb" "$width" "$height" "$stride" FP32 "$dir/output" > "$dir/benchmark.log" 2>&1
  step "Metal $size diagnostic" "$dir/diagnostic.log"
  OMP_NUM_THREADS=8 ZNN_PROFILE_FILE="$dir/operators.csv" ZNN_METAL_PROFILE="$dir/kernels.csv" \
    "$bench" "$weights" metal "$size" 3 "$rgb" "$width" "$height" "$stride" FP32 > "$dir/diagnostic.log" 2>&1
  test -s "$dir/operators.csv.events.csv"
  test -s "$dir/kernels.csv"
  step "Metal $size parity" "$dir/parity.log"
  python3 "$root/tools/compare_model_outputs.py" "$run/$size/metal" "$dir/output" "$dir/parity.json" > "$dir/parity.log"
done
echo "PASS: profiling collected (not a real-time performance verdict)" > "$out/STATUS.txt"
echo "Results: $out"
