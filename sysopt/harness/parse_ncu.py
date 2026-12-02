#!/usr/bin/env python
"""Print a compact table from an `ncu --page details --csv` export."""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict


KEEP = [
    "Duration", "Compute (SM) Throughput", "Memory Throughput", "DRAM Throughput",
    "L1/TEX Cache Throughput", "L2 Cache Throughput",
    "Achieved Occupancy", "Theoretical Occupancy",
    "Registers Per Thread", "Waves Per SM",
    "SM Frequency", "DRAM Frequency", "Elapsed Cycles",
]


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    per = defaultdict(dict)
    meta = {}
    for r in rows:
        kid = r["ID"]
        per[kid][r["Metric Name"]] = (r["Metric Value"], r["Metric Unit"])
        meta[kid] = (r["Kernel Name"], r["Grid Size"], r["Block Size"])

    print(f"{'id':>3} {'kernel':<60} {'dur':>10} {'SM%':>6} {'mem%':>6} {'dram%':>6} {'occ%':>6} {'waves':>6}")
    print("-" * 120)
    for kid, m in per.items():
        name, grid, block = meta[kid]
        short = re.sub(r"<.*", "", name)[:58]
        def g(k):
            v = m.get(k, ("", ""))[0]
            return num(v) if v != "" else float("nan")
        dur = m.get("Duration", ("", ""))
        print(f"{kid:>3} {short:<60} {str(dur[0]):>7}{dur[1]:<3} "
              f"{g('Compute (SM) Throughput'):>6.1f} {g('Memory Throughput'):>6.1f} "
              f"{g('DRAM Throughput'):>6.1f} {g('Achieved Occupancy'):>6.2f} {g('Waves Per SM'):>6.2f}")

    print("\nDetailed:")
    for kid, m in per.items():
        name, grid, block = meta[kid]
        print(f"\n[{kid}] {name}")
        print(f"  grid={grid} block={block}")
        for k in KEEP:
            if k in m and m[k][0] != "":
                print(f"  {k:<32} {m[k][0]:>12} {m[k][1]}")


if __name__ == "__main__":
    main()
