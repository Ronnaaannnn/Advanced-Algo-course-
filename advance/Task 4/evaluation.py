"""
evaluation.py
Compares First-Fit Decreasing (FFD) and Simulated Annealing (SA)
on randomly generated bin packing instances of increasing size,
reporting bin counts vs the lower bound and runtime for each.
"""

import time
import random
import csv

from ffd_heuristic import first_fit_decreasing, lower_bound
from simulated_annealing import simulated_annealing


def generate_items(n, capacity, seed=0):
    rng = random.Random(seed)
    # item sizes between 10% and 70% of capacity, a realistic mix
    return [rng.randint(max(1, capacity // 10), int(capacity * 0.7)) for _ in range(n)]


def time_it(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000  # ms


def run_comparison(sizes, capacity=100):
    rows = []
    for n in sizes:
        items = generate_items(n, capacity, seed=n)
        lb = lower_bound(items, capacity)

        ffd_bins, ffd_ms = time_it(first_fit_decreasing, items, capacity)
        sa_bins, sa_ms = time_it(simulated_annealing, items, capacity, seed=1)

        row = {
            "n_items": n,
            "lower_bound": lb,
            "ffd_bins": len(ffd_bins),
            "sa_bins": len(sa_bins),
            "ffd_time_ms": round(ffd_ms, 2),
            "sa_time_ms": round(sa_ms, 2),
            "ffd_excess_pct": round(100 * (len(ffd_bins) - lb) / lb, 2),
            "sa_excess_pct": round(100 * (len(sa_bins) - lb) / lb, 2),
        }
        rows.append(row)
    return rows


def main():
    sizes = [50, 200, 500]
    rows = run_comparison(sizes)

    with open("evaluation_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'n':>5} | {'LB':>4} | {'FFD bins':>8} | {'SA bins':>7} | {'FFD ms':>8} | {'SA ms':>9}")
    for r in rows:
        print(f"{r['n_items']:>5} | {r['lower_bound']:>4} | {r['ffd_bins']:>8} | "
              f"{r['sa_bins']:>7} | {r['ffd_time_ms']:>8.2f} | {r['sa_time_ms']:>9.2f}")

    print("\nFull results written to evaluation_results.csv")


if __name__ == "__main__":
    main()
