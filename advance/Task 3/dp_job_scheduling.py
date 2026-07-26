"""
dp_job_scheduling.py
Weighted Job Scheduling: choose a subset of non-overlapping jobs
that maximises total profit.

Jobs are sorted by finish time. For each job i, p(i) is the index
of the last job that finishes before job i starts (found via
binary search). Two solvers are provided:

    solve_top_down    -> memoised recursion
    solve_bottom_up   -> iterative tabulation

Both run in O(n log n): O(n log n) to sort + binary search, O(n)
for the DP pass itself.
"""

import bisect
from functools import lru_cache


def _prepare(jobs):
    """jobs: list of (start, finish, profit). Returns jobs sorted by
    finish time plus a p[] array where p[i] is the index (1-based,
    0 = none) of the last compatible job before job i."""
    jobs = sorted(jobs, key=lambda j: j[1])
    finishes = [j[1] for j in jobs]
    p = [0] * (len(jobs) + 1)  # p[i] for job i (1-indexed)

    for i in range(1, len(jobs) + 1):
        start_i = jobs[i - 1][0]
        # last index j (1-indexed) such that finishes[j-1] <= start_i
        idx = bisect.bisect_right(finishes, start_i, 0, i - 1)
        p[i] = idx  # 0 means "no compatible job"

    return jobs, p


def solve_bottom_up(jobs):
    """Returns (max_profit, selected_jobs) using bottom-up tabulation."""
    if not jobs:
        return 0, []

    sorted_jobs, p = _prepare(jobs)
    n = len(sorted_jobs)
    opt = [0] * (n + 1)

    for i in range(1, n + 1):
        profit_i = sorted_jobs[i - 1][2]
        include = profit_i + opt[p[i]]
        exclude = opt[i - 1]
        opt[i] = max(include, exclude)

    # Reconstruct selected jobs
    selected = []
    i = n
    while i > 0:
        profit_i = sorted_jobs[i - 1][2]
        if profit_i + opt[p[i]] > opt[i - 1]:
            selected.append(sorted_jobs[i - 1])
            i = p[i]
        else:
            i -= 1

    selected.reverse()
    return opt[n], selected


def solve_top_down(jobs):
    """Returns (max_profit, selected_jobs) using memoised recursion."""
    if not jobs:
        return 0, []

    sorted_jobs, p = _prepare(jobs)
    n = len(sorted_jobs)

    @lru_cache(maxsize=None)
    def opt(i):
        if i == 0:
            return 0
        profit_i = sorted_jobs[i - 1][2]
        include = profit_i + opt(p[i])
        exclude = opt(i - 1)
        return max(include, exclude)

    best = opt(n)

    # Reconstruct
    selected = []
    i = n
    while i > 0:
        profit_i = sorted_jobs[i - 1][2]
        if profit_i + opt(p[i]) > opt(i - 1):
            selected.append(sorted_jobs[i - 1])
            i = p[i]
        else:
            i -= 1

    opt.cache_clear()
    selected.reverse()
    return best, selected


if __name__ == "__main__":
    # (start, finish, profit)
    jobs = [
        (0, 3, 5),   # A
        (1, 4, 8),   # B
        (3, 6, 4),   # C
        (2, 7, 9),   # D
        (6, 9, 6),   # E
        (5, 8, 3),   # F
        (8, 10, 5),  # G
    ]

    profit_bu, sel_bu = solve_bottom_up(jobs)
    profit_td, sel_td = solve_top_down(jobs)

    print("Bottom-up  -> max profit:", profit_bu, "jobs:", sel_bu)
    print("Top-down   -> max profit:", profit_td, "jobs:", sel_td)
    assert profit_bu == profit_td
