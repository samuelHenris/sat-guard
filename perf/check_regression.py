"""Fail (exit 1) if a benchmark or load-test result breaks its budget.

Usage:
  python perf/check_regression.py --bench bench.json --load load.json
  python perf/check_regression.py --compare BEFORE.json AFTER.json   (print a diff)
"""

import argparse
import json
import sys
from pathlib import Path

BUDGETS = json.loads((Path(__file__).parent / "budgets.json").read_text())


def check(bench: dict | None, load: dict | None) -> list[str]:
    failures = []
    if bench:
        b = BUDGETS["bench"]
        ratio = bench["inference_to_reference_ratio"]
        print(f"inference / single forest pass: {ratio:.2f} (limit {b['max_inference_to_reference_ratio']})")
        if ratio > b["max_inference_to_reference_ratio"]:
            failures.append(
                f"served inference costs {ratio:.2f}x a single forest pass: "
                "extra passes or per-request thread pools are back"
            )
        p50 = bench["total"]["p50_ms"]
        print(f"predict path p50: {p50:.1f} ms (limit {b['max_total_p50_ms']})")
        if p50 > b["max_total_p50_ms"]:
            failures.append(f"predict path p50 {p50:.1f} ms over {b['max_total_p50_ms']} ms")
    if load:
        l = BUDGETS["load"]
        print(f"load test: {load['predict_rps']} req/s, p95 {load['p95_ms']} ms, errors {load['error_rate']:.2%}")
        if load["error_rate"] > l["max_error_rate"]:
            failures.append(f"error rate {load['error_rate']:.2%} under load")
        if load["p95_ms"] > l["max_p95_ms"]:
            failures.append(f"load p95 {load['p95_ms']} ms over {l['max_p95_ms']} ms")
    return failures


def compare(before: dict, after: dict):
    keys = ["predict_rps", "p50_ms", "p95_ms", "p99_ms", "error_rate", "server_threads_max", "server_rss_mb_max"]
    print(f"{'metric':22s} {'before':>10s} {'after':>10s} {'change':>9s}")
    for k in keys:
        if k in before and k in after:
            a, b = before[k], after[k]
            ch = f"{(b - a) / a:+.0%}" if a else "-"
            print(f"{k:22s} {a:>10} {b:>10} {ch:>9s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench")
    ap.add_argument("--load")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*(json.loads(Path(p).read_text()) for p in args.compare))
        return
    bench = json.loads(Path(args.bench).read_text()) if args.bench else None
    load = json.loads(Path(args.load).read_text()) if args.load else None
    failures = check(bench, load)
    for f in failures:
        print("FAIL:", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
