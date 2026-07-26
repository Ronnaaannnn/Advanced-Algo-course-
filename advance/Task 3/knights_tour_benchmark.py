"""
knights_tour_benchmark.py
Times solve_naive vs solve_warnsdorff across increasing board
sizes, with a timeout guard on the naive version since it becomes
infeasible quickly.
"""

import time
import signal
from knights_tour import solve_naive, solve_warnsdorff


class TimeoutError(Exception):
    pass


def _handler(signum, frame):
    raise TimeoutError()


def timed_run(fn, n, timeout_s=5):
    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout_s)
    start = time.perf_counter()
    try:
        fn(n)
        elapsed = time.perf_counter() - start
        signal.alarm(0)
        return elapsed
    except TimeoutError:
        signal.alarm(0)
        return None


def main():
    sizes = [5, 6, 8, 10, 20]
    print(f"{'n':>4} | {'Naive (ms)':>12} | {'Warnsdorff (ms)':>16}")
    for n in sizes:
        naive_t = timed_run(solve_naive, n, timeout_s=5)
        warn_t = timed_run(solve_warnsdorff, n, timeout_s=15)

        naive_str = f"{naive_t*1000:.1f}" if naive_t is not None else "timeout"
        warn_str = f"{warn_t*1000:.1f}" if warn_t is not None else "timeout"
        print(f"{n:>4} | {naive_str:>12} | {warn_str:>16}")


if __name__ == "__main__":
    main()
