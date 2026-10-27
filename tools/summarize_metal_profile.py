"""Summarize a diagnostic run; totals include initialization and warm-up."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

source = Path(sys.argv[1])
groups = defaultdict(lambda: {"calls": 0, "gpu_ms": 0.0, "submit_wait_ms": 0.0})
with source.open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    group = groups[row["label"]]
    group["calls"] += 1
    for key in ("gpu_ms", "submit_wait_ms"):
        group[key] += float(row[key])
result = {
    "scope": "Entire diagnostic process including initialization and warm-up; serialized, not benchmark timing",
    "kernels": sorted((dict(label=k, **v) for k, v in groups.items()),
                      key=lambda v: v["gpu_ms"], reverse=True),
    "last_memory_counters": {k: int(rows[-1][k]) for k in
                             ("allocations", "reuses", "cached_bytes")} if rows else {},
}
destination = source.with_suffix(".summary.json")
destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(destination)
