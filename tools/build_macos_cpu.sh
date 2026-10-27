#!/usr/bin/env bash
# Build the exact oneDNN version used by ZNN headers; install only in the output tree.
set -Eeuo pipefail
trap 'code=$?; printf "ERROR: build_macos_cpu.sh line %s (exit=%s): %s\n" "$LINENO" "$code" "$BASH_COMMAND" >&2; exit "$code"' ERR
[[ $(uname -s) == Darwin ]] || { echo 'Requires macOS'; exit 2; }
out=${1:?Usage: build_macos_cpu.sh new_dependency_directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
command -v brew >/dev/null || { echo 'Install Homebrew and libomp, then retry.'; exit 2; }
brew list libomp >/dev/null 2>&1 || brew install libomp
omp=$(brew --prefix libomp)
if [[ ! -f "$out/oneDNN-3.13.4/CMakeLists.txt" ]]; then
curl --fail --location --retry 3 \
  https://github.com/uxlfoundation/oneDNN/archive/refs/tags/v3.13.4.tar.gz -o "$out/onednn.tar.gz"
tar -xzf "$out/onednn.tar.gz" -C "$out"
fi
test -f "$omp/lib/libomp.dylib"
python3 "$(dirname "$0")/patch_onednn_asimd.py" "$out/oneDNN-3.13.4"
blas=${ZNN_MAC_BLAS_VENDOR:-ACCELERATE}
blas_args=("-DONEDNN_BLAS_VENDOR=$blas")
if [[ "$blas" == ACCELERATE ]]; then
  sdk=$(xcrun --sdk macosx --show-sdk-path)
  headers="$sdk/System/Library/Frameworks/Accelerate.framework/Headers"
  test -f "$headers/Accelerate.h" || { echo "Missing Accelerate SDK headers: $headers" >&2; exit 2; }
  blas_args+=("-DBLAS_INCLUDE_DIR=$headers")
fi
cmake -S "$out/oneDNN-3.13.4" -B "$out/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$out/install" \
  -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_LIBRARY_TYPE=SHARED \
  -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_GPU_RUNTIME=NONE \
  "${blas_args[@]}" \
  -DCMAKE_PREFIX_PATH="$omp" \
  "-DCMAKE_SHARED_LINKER_FLAGS=-L$omp/lib -Wl,-rpath,$omp/lib -lomp" \
  "-DCMAKE_CXX_FLAGS=-I$omp/include" \
  '-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp' \
  -DOpenMP_CXX_LIB_NAMES=omp "-DOpenMP_omp_LIBRARY=$omp/lib/libomp.dylib"
# Canonical options override cached values; legacy DNNL_ aliases do not.
if ! grep -Fx "ONEDNN_BLAS_VENDOR:STRING=$blas" "$out/build/CMakeCache.txt"; then
  echo "ERROR: effective oneDNN BLAS vendor differs from requested $blas" >&2
  exit 2
fi
cmake --build "$out/build" --parallel "${METAL_BUILD_JOBS:-$(sysctl -n hw.logicalcpu)}"
cmake --install "$out/build"
test -f "$out/install/lib/libdnnl.3.dylib"
file "$out/install/lib/libdnnl.3.dylib"
otool -L "$out/install/lib/libdnnl.3.dylib"

# Require a real runtime dependency, not just OpenMP compile flags.
otool -L "$out/install/lib/libdnnl.3.dylib" | grep -q libomp

if [[ "$blas" == ACCELERATE ]]; then
  if ! otool -L "$out/install/lib/libdnnl.3.dylib" | grep -q Accelerate; then
    echo "ERROR: installed oneDNN does not link Accelerate; do not run acceptance." >&2
    exit 2
  fi
fi
printf 'DNNL_BLAS_VENDOR=%s\n' "$blas" > "$out/blas-config.txt"
shasum -a 256 "$out/install/lib/libdnnl.3.dylib" > "$out/installed.sha256"
cat "$out/installed.sha256"
