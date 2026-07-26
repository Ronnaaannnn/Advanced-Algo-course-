"""
benchmark_task5.py
Compares sequential BFS against threaded and multiprocessing
parallel BFS across different worker counts, reporting wall-clock
time and speed-up relative to the sequential baseline. Demonstrates
the effect of Python's GIL: threading should show speed-up close
to 1.0x, while multiprocessing should show real speed-up.
"""

import time
import csv

from graph_gen import generate_graph
from sequential_bfs import sequential_bfs
from parallel_bfs_threading import parallel_bfs_threading
from parallel_bfs_multiprocessing import parallel_bfs_multiprocessing


def time_it(fn, *args, **kwargs):
    start = time.perf_counter()
    fn(*args, **kwargs)
    return (time.perf_counter() - start) * 1000  # ms


def main():
    import os
    cpu_count = os.cpu_count()
    print(f"Detected CPU cores: {cpu_count}")
    if cpu_count is not None and cpu_count < 2:
        print("WARNING: fewer than 2 CPU cores available on this machine.")
        print("Multiprocessing cannot show real parallel speed-up without a")
        print("second physical core; results below will show overhead only,")
        print("not the algorithm's true scaling behaviour. Re-run on a")
        print("multi-core machine for representative speed-up figures.\n")

    num_vertices = 60000
    num_edges = 300000
    graph = generate_graph(num_vertices, num_edges, seed=1)
    source = 0

    seq_time = time_it(sequential_bfs, graph, source)
    print(f"Sequential BFS: {seq_time:.2f} ms")

    worker_counts = [1, 2, 4, 8]
    rows = []

    for workers in worker_counts:
        if workers == 1:
            thread_time = seq_time
            mp_time = seq_time
        else:
            thread_time = time_it(parallel_bfs_threading, graph, source, workers)
            mp_time = time_it(parallel_bfs_multiprocessing, graph, source, workers)

        rows.append({
            "workers": workers,
            "threading_ms": round(thread_time, 2),
            "multiprocessing_ms": round(mp_time, 2),
            "speedup_threading": round(seq_time / thread_time, 3),
            "speedup_multiprocessing": round(seq_time / mp_time, 3),
        })

    with open("bfs_benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'Workers':>8} | {'Threading(ms)':>14} | {'MP(ms)':>9} | {'Speedup(T)':>11} | {'Speedup(MP)':>12}")
    for r in rows:
        print(f"{r['workers']:>8} | {r['threading_ms']:>14.2f} | {r['multiprocessing_ms']:>9.2f} "
              f"| {r['speedup_threading']:>11.3f} | {r['speedup_multiprocessing']:>12.3f}")

    print("\nFull results written to bfs_benchmark_results.csv")


if __name__ == "__main__":
    main()
