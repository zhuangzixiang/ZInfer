#!/usr/bin/env python3
"""Compare four UniFP raw FP32 outputs; standard library only, no numpy."""
import argparse
from array import array
import json
import math
from pathlib import Path
import sys


def compare(reference, actual, atol, rtol):
    results = []
    for index, name in enumerate(("p3", "p4", "p5", "mask_logits")):
        values = []
        for prefix in (reference, actual):
            path = Path(f"{prefix}_{index}.f32")
            raw = path.read_bytes()
            if not raw or len(raw) % 4:
                raise ValueError(f"Empty/malformed FP32 file: {path}")
            v = array("f")
            v.frombytes(raw)
            if sys.byteorder != "little":
                v.byteswap()
            values.append(v)
        a, b = values
        if len(a) != len(b):
            raise ValueError(f"Output size mismatch: {name}")
        maximum = total = 0.0
        failures = nonfinite = 0
        for x, y in zip(a, b):
            if not (math.isfinite(x) and math.isfinite(y)):
                nonfinite += 1
                continue
            error = abs(x - y)
            maximum = max(maximum, error)
            total += error
            failures += error > atol + rtol * abs(x)
        results.append(dict(output=name, elements=len(a), max_abs=maximum,
                            mean_abs=total / len(a), mismatches=failures,
                            nonfinite=nonfinite))
    return dict(passed=all(not r["mismatches"] and not r["nonfinite"] for r in results),
                atol=atol, rtol=rtol, reference=str(reference), actual=str(actual), outputs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("actual")
    parser.add_argument("output_json")
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    args = parser.parse_args()
    if not (math.isfinite(args.atol) and math.isfinite(args.rtol)
            and args.atol >= 0 and args.rtol >= 0):
        parser.error("tolerances must be finite and nonnegative")
    result = compare(args.reference, args.actual, args.atol, args.rtol)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
