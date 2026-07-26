"""
dp_benchmark.py
Compares runtime of top-down (memoised recursion) vs bottom-up
(tabulation) solutions for weighted job scheduling as n grows.
"""

import time
import random
import sys

from dp_job_scheduling import solve_top_down, solve_bottom_up


def generate_jobs(n, seed=1):
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        start = rng.randint(0, 10_000)
        duration = rng.randint(1, 50)
        finish = start + duration
        profit = rng.randint(1, 1000)
        jobs.append((start, finish, profit))
    return jobs


def time_it(fn, *args):
    start = time.perf_counter()
    fn(*args)
    return (time.perf_counter() - start) * 1000  # ms


def main():
    sizes = [100, 1000, 10000]
    # top-down uses Python recursion; guard against RecursionError
    sys.setrecursionlimit(200_000)

    print(f"{'n':>7} | {'Top-down (ms)':>14} | {'Bottom-up (ms)':>15}")
    for n in sizes:
        jobs = generate_jobs(n)
        t_top = time_it(solve_top_down, jobs)
        t_bottom = time_it(solve_bottom_up, jobs)
        print(f"{n:>7} | {t_top:>14.3f} | {t_bottom:>15.3f}")


if __name__ == "__main__":
    main()
