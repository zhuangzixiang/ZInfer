"""Native convolution, adjacent graph fusion and CPU tiling; interleaved acceptance."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if sys.platform != "darwin":
    raise SystemExit("Requires macOS")
root = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]).resolve()
inputs = json.loads((run / "inputs.json").read_text())
weights = next(p for p in inputs["files"] if p.endswith(".ufp"))
rgb = next(p for p in inputs["files"] if p.endswith(".rgb"))
out = root / "build" / time.strftime("mac-native-%Y%m%d-%H%M%S")
out.mkdir()
env = os.environ.copy()
for key in list(env):
    if key.startswith(("ZNN_", "UNIFP_", "OMP_", "VECLIB_", "ONEDNN_VERBOSE", "DNNL_VERBOSE")):
        env.pop(key)
env.update(ZNN_ONEDNN_LIBRARY=str(Path(env["METAL_CPU_DEPS_DIR"]) / "install/lib/libdnnl.3.dylib"),
           ZNN_STRICT_NATIVE="1", ZNN_ONEDNN_DIAGNOSTICS="1", OMP_DYNAMIC="FALSE",
           OMP_MAX_ACTIVE_LEVELS="1", VECLIB_MAXIMUM_THREADS="1")
omp = subprocess.check_output(["brew", "--prefix", "libomp"], text=True).strip()
env["DYLD_LIBRARY_PATH"] = f"{run / 'znn'}:{omp}/lib:" + env.get("DYLD_LIBRARY_PATH", "")
iterations = max(300, int(os.environ.get("NATIVE_TEST_ITERATIONS", "1000")))
library = run / "unifp/libznn.dylib"
assert library.read_bytes() == (run / "znn/libznn.dylib").read_bytes(), "Run profile_macos_chain.sh first"
(out / "配置.json").write_text(json.dumps(dict(inputs=inputs, iterations=iterations,
    planned_interleaved_rounds=max(2, int(os.environ.get("NATIVE_TEST_ROUNDS", "3"))),
    library_sha256=hashlib.sha256(library.read_bytes()).hexdigest()), indent=2))
modes = [("hybrid_narrow", "metal", {"ZNN_METAL_MPS": "1", "ZNN_METAL_CONV": "hybrid_narrow"}),
         ("graph_conv", "metal", {"ZNN_METAL_MPS": "1", "ZNN_METAL_GRAPH": "conv"}),
         ("graph_chain", "metal", {"ZNN_METAL_MPS": "1", "ZNN_METAL_GRAPH": "chain"}),
         ("cpu_recommended", "cpu", {"UNIFP_PREPARE_CONV": "1"}),
         ("cpu_depthwise_tile", "cpu", {"UNIFP_PREPARE_CONV": "1", "ZNN_CPU_DEPTHWISE_TILE": "1"})]
rounds = max(2, int(os.environ.get("NATIVE_TEST_ROUNDS", "3")))
rows = []
stage = "initialization"

def execute(command, environment, log):
    print(stage, flush=True)
    with log.open("w") as f:
        result = subprocess.run(command, env=environment, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-40:]), flush=True)
        raise RuntimeError(f"exit={result.returncode}: {log}")

print(f"Results: {out}", flush=True)
try:
    for name, backend, settings in modes:
        current = dict(env, OMP_NUM_THREADS="8", **settings)
        stage = f"framework tests: {name}"
        log = out / f"tests_{name}.log"
        test_current = dict(current)
        if name == "cpu_depthwise_tile":
            test_current["ZNN_CPU_DEPTHWISE_NATIVE"] = "1"  # exercise small boundary cases too
        execute([str(run / "znn/ztestkit/ztestkit")], test_current, log)
        assert "ZTESTKIT ALL GREEN" in log.read_text()
        if backend == "metal":
            assert "dev=2" in log.read_text(), "Metal tests did not run"
        for size in (640, 320):
            directory = out / str(size) / name
            directory.mkdir(parents=True)
            current.update(OMP_NUM_THREADS="8" if size == 640 else "4",
                           ZNN_CPU_GRAIN="32768" if size == 640 else "0")
            command = [str(run / "unifp/unifp_bench"), weights, backend, str(size),
                str(iterations), rgb, str(inputs["width"]), str(inputs["height"]),
                str(inputs["stride"]), "FP32"]
            stage = f"benchmark: {size}/{name} ({iterations} frames)"
            execute(command + [str(directory / "output")],
                dict(current, UNIFP_BENCH_FRAMES_CSV=str(directory / "frames.csv")),
                directory / "benchmark.log")
            stage = f"parity: {size}/{name}"
            execute([sys.executable, str(root / "tools/compare_model_outputs.py"),
                str(run / str(size) / "cpu"), str(directory / "output"),
                str(directory / "parity.json")], current, directory / "parity.log")
            assert json.loads((directory / "parity.json").read_text())["passed"]
            metrics = dict(re.findall(r"\b(call_mean_ms|call_p99_ms|call_max_ms)=([\d.]+)",
                (directory / "benchmark.log").read_text()))
            rows.append(dict(size=size, mode=name, repeat=0, **metrics))
            command[4] = "3"
            stage = f"diagnostic: {size}/{name}"
            diagnostic = dict(current, ZNN_PROFILE_FILE=str(directory / "operators.csv"))
            if backend == "metal":
                diagnostic["ZNN_METAL_PROFILE"] = str(directory / "kernels.csv")
            execute(command, diagnostic, directory / "diagnostic.log")
            if name.startswith("graph"):
                kernels = (directory / "kernels.csv").read_text()
                assert "mpsgraph_conv" in kernels, "Native graph convolution not exercised"
                if name == "graph_chain":
                    assert "mpsgraph_conv_norm" in kernels, "Adjacent graph normalization not exercised"
            if name.startswith("hybrid"):
                assert "conv_simd" in (directory / "kernels.csv").read_text(), "SIMD convolution path not executed"
            if name.startswith("hybrid"):
                kernels = (directory / "kernels.csv").read_text()
                assert "mps_gemm" in kernels and "conv_columns" in kernels, "Hybrid MPS path not exercised"
                with (directory / "kernels.csv").open() as f:
                    for event in csv.DictReader(f):
                        if event["label"].startswith("conv_simd"):
                            shapes = event["operator_context"].split("|")[-1].split(";")
                            assert len(shapes)>1 and shapes[1].split("x")[-2:] != ["1", "1"], "Pointwise convolution incorrectly routed to SIMD"
                if "narrow" in name:
                    assert "conv_simd_narrow" in kernels, "Narrow SIMD path not exercised"
                else:
                    assert "convtile_narrow" in kernels, "Baseline narrow tile not exercised"
    # Rotate and reverse candidate order; keep each round in a separate directory.
    # Round zero above is a correctness screen, not an interleaved performance verdict.
    for repeat in range(1, rounds + 1):
        order = modes[repeat % len(modes):] + modes[:repeat % len(modes)]
        if repeat % 2 == 0:
            order = list(reversed(order))
        for size in (640, 320):
            for name, backend, settings in order:
                directory = out / "交错复测" / str(repeat) / str(size) / name
                directory.mkdir(parents=True)
                current = dict(env, OMP_NUM_THREADS="8" if size == 640 else "4",
                    ZNN_CPU_GRAIN="32768" if size == 640 else "0", **settings)
                command = [str(run / "unifp/unifp_bench"), weights, backend, str(size),
                    str(iterations), rgb, str(inputs["width"]), str(inputs["height"]),
                    str(inputs["stride"]), "FP32"]
                stage = f"interleaved round {repeat}: {size}/{name}"
                execute(command, dict(current, UNIFP_BENCH_FRAMES_CSV=str(directory / "frames.csv")),
                    directory / "benchmark.log")
                metrics = dict(re.findall(r"\b(call_mean_ms|call_p99_ms|call_max_ms)=([\d.]+)",
                    (directory / "benchmark.log").read_text()))
                rows.append(dict(size=size, mode=name, repeat=repeat, **metrics))
                with (directory / "frames.csv").open() as f:
                    frames = list(csv.DictReader(f))
                assert len(frames) == iterations, "Missing per-frame timings"
                worst = sorted(frames, key=lambda r: -float(r["call_ms"]))[:20]
                with (directory / "最长帧阶段.csv").open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=worst[0].keys())
                    writer.writeheader();writer.writerows(worst)
    with (out / "性能对比.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "STATUS.txt").write_text("PASS: correctness and timings collected; no automatic promotion of MPS\n")
except Exception:
    (out / "STATUS.txt").write_text(f"FAIL: {stage}\n")
    raise
