"""Repeat CPU thread policies in alternating order; never choose a global default."""
import csv
import itertools
import json
import os
from pathlib import Path
import re
import statistics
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
bench = run / "unifp/unifp_bench"
deps = Path(os.environ["METAL_CPU_DEPS_DIR"])
out = root / "build" / time.strftime("mac-threads-%Y%m%d-%H%M%S")
out.mkdir()
env = os.environ.copy()
for key in ("ZNN_PROFILE_FILE", "ZNN_METAL_PROFILE", "ONEDNN_VERBOSE", "DNNL_VERBOSE",
            "ZNN_NO_ONEDNN", "ZNN_FORCE_REF", "UNIFP_BENCH_RGB_LIST",
            "ZNN_CPU_DEPTHWISE_OFF", "ZNN_CPU_DEPTHWISE_NATIVE", "ZNN_METAL_MPS", "ZNN_METAL_MPS_CONV", "ZNN_METAL_CONV", "ZNN_METAL_FUSION", "OMP_THREAD_LIMIT", "OMP_NUM_THREADS",
            "UNIFP_PREPARE_CONV", "VECLIB_MAXIMUM_THREADS", "ZNN_CPU_GRAIN"):
    env.pop(key, None)
env.update(ZNN_ONEDNN_LIBRARY=str(deps / "install/lib/libdnnl.3.dylib"),
           ZNN_STRICT_NATIVE="1", OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1")
omp = subprocess.check_output(["brew", "--prefix", "libomp"], text=True).strip()
env["DYLD_LIBRARY_PATH"] = f"{run / 'znn'}:{omp}/lib:" + env.get("DYLD_LIBRARY_PATH", "")
iterations = max(30, int(os.environ.get("THREAD_TEST_ITERATIONS", "50")))
rounds = max(2, int(os.environ.get("THREAD_TEST_ROUNDS", "2")))
policies = list(itertools.product((4, 8), (0, 1), ("default", "1"), (0, 32768)))
rows = []
(out / "配置.json").write_text(json.dumps(dict(iterations=iterations, rounds=rounds,
    policies=policies, source=str(run), inputs=inputs, environment={k:v for k,v in env.items() if k.startswith(("OMP_", "ZNN_", "VECLIB_", "DYLD_"))}), ensure_ascii=False, indent=2))
print(f"Results: {out}", flush=True)
try:
    for size in (640, 320):
        for repeat in range(rounds):
            for threads, prepared, blas, grain in (policies if repeat % 2 == 0 else policies[::-1]):
                name = f"{size}-r{repeat}-t{threads}-p{prepared}-blas{blas}-g{grain}"
                directory = out / name
                directory.mkdir()
                current = dict(env, OMP_NUM_THREADS=str(threads),
                    UNIFP_PREPARE_CONV=str(prepared), ZNN_CPU_GRAIN=str(grain),
                    UNIFP_BENCH_FRAMES_CSV=str(directory / "frames.csv"))
                if blas != "default":
                    current["VECLIB_MAXIMUM_THREADS"] = blas
                print(name, flush=True)
                command = [str(bench), weights, "cpu", str(size), str(iterations), rgb,
                    str(inputs["width"]), str(inputs["height"]), str(inputs["stride"]),
                    "FP32", str(directory / "output")]
                with (directory / "benchmark.log").open("w") as log:
                    subprocess.run(command, env=current, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run([sys.executable, str(root / "tools/compare_model_outputs.py"),
                    str(run / str(size) / "cpu"), str(directory / "output"),
                    str(directory / "parity.json")], stdout=subprocess.DEVNULL, check=True)
                assert json.loads((directory / "parity.json").read_text())["passed"]
                metrics = dict(re.findall(r"\b(call_mean_ms|call_p99_ms|call_max_ms)=([\d.]+)",
                    (directory / "benchmark.log").read_text()))
                rows.append(dict(size=size, threads=threads, prepared=prepared, blas=blas,
                    grain=grain, repeat=repeat, **{k: float(v) for k, v in metrics.items()}))
                # Outputs can be large. Delete only these newly generated comparison files.
                for tensor in directory.glob("output_*.f32"):
                    tensor.unlink()
    with (out / "各轮耗时.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = ["# CPU 线程策略复测", "", "正式 RGB 完整调用；每轮顺序反转，所有输出对拍通过。",
        "VECLIB_MAXIMUM_THREADS 是实验控制，不保证所有系统版本都遵守；不能当作实际线程数。",
        "", "| 尺寸 | OMP 上限 | 预打包 | BLAS 上限 | 工作粒度 | 各轮均值中位数 ms | 最差 P99 ms |",
        "|---|---|---|---|---|---|---|"]
    summaries = []
    for size in (640, 320):
        for t, p, b, g in policies:
            group = [r for r in rows if (r['size'], r['threads'], r['prepared'], r['blas'], r['grain']) == (size,t,p,b,g)]
            summaries.append((size, statistics.median(r['call_mean_ms'] for r in group), t,p,b,g,
                              max(r['call_p99_ms'] for r in group)))
    for size, mean, t,p,b,g,p99 in sorted(summaries):
        report.append(f"| {size} | {t} | {p} | {b} | {g} | {mean:.3f} | {p99:.3f} |")
    (out / "线程策略结果.md").write_text("\n".join(report), encoding="utf-8")
    (out / "STATUS.txt").write_text("PASS\n")
except Exception:
    (out / "STATUS.txt").write_text("FAIL: inspect last benchmark/parity log\n")
    raise
