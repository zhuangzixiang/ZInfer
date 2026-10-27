#!/usr/bin/env bash
# macOS: build ZNN + UniFP, require actual Metal tests, compare raw outputs,
# then benchmark CPU-resident RGB at 640 and 320. Never modifies input assets.
set -Eeuo pipefail
if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo "Usage: bash $0 UniFP_dir weights.ufp input.rgb width height stride [new_output_dir]" >&2
  exit 2
fi
[[ $(uname -s) == Darwin ]] || { echo 'Requires a real macOS Metal host.' >&2; exit 2; }
for tool in cmake python3 xcrun; do
  command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 2; }
done
xcrun --find clang++ >/dev/null
znn=$(cd "$(dirname "$0")/.." && pwd)
unifp=$(cd "$1" && pwd)
weights=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$2")
rgb=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$3")
width=$4; height=$5; stride=$6
out=${7:-"$znn/build/metal-regression-$(date +%Y%m%d-%H%M%S)"}
[[ ! -e "$out" ]] || { echo 'Output directory must be new.' >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=preflight
trap 'printf "FAILED: %s\n" "$stage" > "$out/STATUS.txt"' ERR INT TERM
run() { local log=$1; shift; "$@" 2>&1 | tee "$out/$log"; }
python3 - "$weights" "$rgb" "$width" "$height" "$stride" "$out" <<'PY'
import hashlib, json, pathlib, platform, sys
w, rgb, width, height, stride, out = sys.argv[1:]
width, height, stride = map(int, (width, height, stride))
assert width > 0 and 0 < height <= 32768 and width*3 <= stride <= 1 << 26
assert pathlib.Path(rgb).stat().st_size >= stride*height, 'Truncated RGB input'
result = dict(platform=platform.platform(), architecture=platform.machine(),
              width=width, height=height, stride=stride, rgb_decode_excluded=True,
              files={p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in (w,rgb)})
pathlib.Path(out, 'inputs.json').write_text(json.dumps(result, indent=2)+'\n')
PY
{
  sw_vers
  uname -m
  cmake --version
  xcrun clang++ --version
  system_profiler SPDisplaysDataType
  for source in "$znn" "$unifp"; do
    if git -C "$source" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      git -C "$source" rev-parse HEAD
      git -C "$source" status --short
    else
      echo "$source: source archive (see SOURCE_MANIFEST.json if supplied)"
    fi
  done
} > "$out/environment.txt" 2>&1
unset ZNN_METAL_PROFILE ZNN_METAL_DIRECT_CONV ZNN_METAL_POOL_MB
unset ZNN_FORCE_REF ZNN_NO_ONEDNN ZNN_METAL_EAGER ZNN_PROFILE_FILE
unset UNIFP_PREPARE_CONV UNIFP_CPU_POOL_MB UNIFP_BENCH_RGB_LIST UNIFP_BENCH_FRAMES_CSV
export ZNN_STRICT_NATIVE=1
export OMP_NUM_THREADS=${METAL_TEST_THREADS:-8}
iterations=${METAL_TEST_ITERATIONS:-100}
jobs=${METAL_BUILD_JOBS:-$(sysctl -n hw.logicalcpu)}
stage=dependencies
run deps_eigen.log bash "$znn/tools/restore_deps.sh" eigen
run deps_onednn_headers.log bash "$znn/tools/restore_deps.sh" onednn
stage=onednn_header_check
run onednn_header_check.log xcrun clang++ -std=c++17 -fsyntax-only \
  -I "$znn/third_party/onednn/include" "$znn/tools/check_onednn_headers.cpp"
stage=cpu_dependencies
cpu_deps=${METAL_CPU_DEPS_DIR:-"$out/cpu-deps"}
mkdir -p "$cpu_deps"
cpu_deps=$(cd "$cpu_deps" && pwd)
run cpu_dependencies.log bash "$znn/tools/build_macos_cpu.sh" "$cpu_deps"
omp=$(brew --prefix libomp)
export ZNN_ONEDNN_LIBRARY="$cpu_deps/install/lib/libdnnl.3.dylib"
export ZNN_ONEDNN_DIAGNOSTICS=1
export DYLD_LIBRARY_PATH="$cpu_deps/install/lib:$omp/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
stage=build_znn
run configure_znn.log cmake -S "$znn" -B "$out/znn" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OBJCXX_STANDARD=17 \
  -DZNN_APPLE_OPENMP=ON "-DCMAKE_PREFIX_PATH=$omp" \
  "-DCMAKE_CXX_FLAGS=-I$omp/include" \
  '-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp' \
  -DOpenMP_CXX_LIB_NAMES=omp "-DOpenMP_omp_LIBRARY=$omp/lib/libomp.dylib" \
  -DZNN_BUILD_DLL=ON -DZNN_METAL=ON -DZNN_CUDA=OFF -DZNN_VULKAN=OFF \
  -DZNN_BUILD_TESTKIT=ON -DZNN_BUILD_TESTS=OFF -DZNN_BUILD_EXAMPLES=OFF
run build_znn.log cmake --build "$out/znn" --parallel "$jobs" --target znn ztestkit
export DYLD_LIBRARY_PATH="$out/znn${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
stage=framework_regression
run ztestkit.log "$out/znn/ztestkit/ztestkit"
grep -Eq 'dev=2[[:space:]]' "$out/ztestkit.log" || { echo 'Metal was skipped; refusing PASS.' >&2; false; }
grep -q 'ZTESTKIT ALL GREEN' "$out/ztestkit.log"
stage=framework_without_pool
ZNN_METAL_POOL_MB=0 ZNN_METAL_DIRECT_CONV=1 run ztestkit_reference.log "$out/znn/ztestkit/ztestkit"
grep -q 'ZTESTKIT ALL GREEN' "$out/ztestkit_reference.log"
stage=build_unifp
run configure_unifp.log cmake -S "$unifp" -B "$out/unifp" \
  -DCMAKE_BUILD_TYPE=Release -DZNN_DIR="$znn" -DZNN_BINARY_DIR="$out/znn"
run build_unifp.log cmake --build "$out/unifp" --parallel "$jobs" \
  --target unifp_bench unifp_infer unifp_eval unifp_train
# train/eval currently require CUDA at runtime: build them, do not claim Metal training support.
shasum -a 256 "$out/znn/libznn.dylib" "$out/unifp/unifp_bench" > "$out/binaries.sha256"
for size in 640 320; do
  dir="$out/$size"
  mkdir -p "$dir"
  stage="cpu_benchmark_$size"
  export UNIFP_BENCH_FRAMES_CSV="$dir/cpu.frames.csv"
  run "$size/cpu.log" "$out/unifp/unifp_bench" "$weights" cpu "$size" "$iterations" "$rgb" "$width" "$height" "$stride" FP32 "$dir/cpu"
  grep -q 'onednn_available=1' "$dir/cpu.log" || { echo 'CPU acceleration unavailable; refusing acceptance.'; false; }
  stage="metal_benchmark_$size"
  export UNIFP_BENCH_FRAMES_CSV="$dir/metal.frames.csv"
  run "$size/metal.log" "$out/unifp/unifp_bench" "$weights" metal "$size" "$iterations" "$rgb" "$width" "$height" "$stride" FP32 "$dir/metal"
  unset UNIFP_BENCH_FRAMES_CSV
  stage="model_parity_$size"
  run "$size/parity.log" python3 "$znn/tools/compare_model_outputs.py" "$dir/cpu" "$dir/metal" "$dir/parity.json"
  stage="metal_reference_$size"
  ZNN_METAL_DIRECT_CONV=1 ZNN_METAL_POOL_MB=0 run "$size/reference.log" "$out/unifp/unifp_bench" "$weights" metal "$size" "$iterations" "$rgb" "$width" "$height" "$stride" FP32 "$dir/reference"
  run "$size/reference_parity.log" python3 "$znn/tools/compare_model_outputs.py" "$dir/reference" "$dir/metal" "$dir/reference_parity.json"
  stage="metal_profile_$size"
  ZNN_METAL_PROFILE="$dir/kernels.csv" run "$size/profile.log" "$out/unifp/unifp_bench" "$weights" metal "$size" 3 "$rgb" "$width" "$height" "$stride" FP32
  run "$size/profile_summary.log" python3 "$znn/tools/summarize_metal_profile.py" "$dir/kernels.csv"
  # Profiling deliberately serializes kernels; never use profile.log as benchmark timing.
done
stage=complete
printf 'PASS: build + actual Metal matrix + CPU/Metal four-output parity + 640/320 RGB benchmark\n' > "$out/STATUS.txt"
echo "Results: $out"
cat "$out/STATUS.txt"
