#!/usr/bin/env python3
"""Recompute paper JCT statistics from original task records."""

import argparse
import csv
import math
import statistics as st
from pathlib import Path
from collections import defaultdict

STAGES = (
    "test",
    "test_repeats",
    "test_repeats_t2_t4",
    "test_static_bound",
    "test7",
)

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def nearest_rank(xs, p):
    return sorted(xs)[math.ceil(p * len(xs)) - 1]

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(root):
    records = []
    seen = set()

    for stage in STAGES:
        for path in sorted((root / stage).rglob("tasks.csv")):
            trace, policy, rep = path.relative_to(
                root / stage
            ).parts[:3]

            key = (trace, policy, rep)

            if key in seen:
                raise ValueError(f"Duplicate run: {key}")

            seen.add(key)

            tasks = read_csv(path)
            xs = [
                float(t["latency_s"])
                for t in tasks
                if t["status"] == "completed"
            ]

            records.append({
                "workload": trace,
                "policy": policy,
                "rep": rep,
                "agents": len(tasks),
                "completed": len(xs),
                "full_completion": len(xs) == len(tasks),
                "mean_jct_s": st.mean(xs) if xs else None,
                "median_jct_s": st.median(xs) if xs else None,
                "maximum_jct_s": max(xs) if xs else None,
                "legacy_p50_s": nearest_rank(xs, .5) if xs else None,
                "legacy_p95_s": nearest_rank(xs, .95) if xs else None,
                "source": str(path),
            })

    grouped = defaultdict(list)

    for r in records:
        grouped[(r["workload"], r["policy"])].append(r)

    metrics = (
        "mean_jct_s",
        "median_jct_s",
        "maximum_jct_s",
        "legacy_p50_s",
        "legacy_p95_s",
    )

    aggregated = []

    for (workload, policy), runs in sorted(grouped.items()):
        full = [
            r for r in runs
            if r["full_completion"] and r["completed"] > 0
        ]

        row = {
            "workload": workload,
            "policy": policy,
            "runs": len(runs),
            "fully_completed_runs": len(full),
        }

        for metric in metrics:
            values = [r[metric] for r in full]
            row[metric + "_mean"] = (
                st.mean(values) if values else None
            )
            row[metric + "_sd"] = (
                st.stdev(values) if len(values) > 1 else None
            )

        aggregated.append(row)

    out = root / "paper_statistics"
    out.mkdir(exist_ok=True)

    write_csv(out / "jct_per_run.csv", records)
    write_csv(out / "jct_aggregate.csv", aggregated)

    print(f"Processed {len(records)} runs.")
    print(f"Wrote results to {out}")
    print()

    lookup = {
        (r["workload"], r["policy"]): r
        for r in aggregated
    }

    comparisons = []

    for workload in sorted({r["workload"] for r in aggregated}):
        fixed = lookup.get((workload, "best_fixed"))
        dynamic = lookup.get((workload, "dynamic"))

        if not fixed or not dynamic:
            continue

        print(workload)

        for metric in metrics[:3]:
            f = fixed[metric + "_mean"]
            d = dynamic[metric + "_mean"]

            if f is None or d is None or f == 0:
                continue

            change = 100 * (d / f - 1)

            comparisons.append({
                "workload": workload,
                "metric": metric,
                "fixed": f,
                "dynamic": d,
                "change_pct": change,
            })

            print(
                f"  {metric:18s}: "
                f"{f:8.2f} -> {d:8.2f} "
                f"({change:+.2f}%)"
            )

    write_csv(out / "jct_comparison.csv", comparisons)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
