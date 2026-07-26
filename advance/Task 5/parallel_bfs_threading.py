"""
parallel_bfs_threading.py
Level-synchronous parallel BFS using Python's threading module via
a persistent ThreadPoolExecutor (created once and reused across
every level, avoiding per-level thread creation overhead). Each
level (frontier) is split into chunks and processed by the pool.
The shared `visited` set is the critical section, protected by a
mutex (threading.Lock) so that no node is discovered twice.

Because of the Global Interpreter Lock (GIL), only one thread can
execute Python bytecode at a time. This version is therefore
expected to show little to no real speed-up on this CPU-bound
workload -- it mainly demonstrates correct synchronisation
(mutex-protected critical section) rather than true parallelism.
"""

import threading
from concurrent.futures import ThreadPoolExecutor


def _process_chunk(args):
    chunk, graph, visited, lock = args
    local = []
    for node in chunk:
        for neighbour in graph[node]:
            with lock:                      # acquire mutex
                if neighbour not in visited:
                    visited.add(neighbour)  # critical section
                    local.append(neighbour)
            # lock released automatically at end of `with` block
    return local


def parallel_bfs_threading(graph, source, num_workers=4):
    visited = {source}
    frontier = [source]
    order = [source]
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        while frontier:
            chunk_size = max(1, len(frontier) // num_workers)
            chunks = [frontier[i:i + chunk_size] for i in range(0, len(frontier), chunk_size)]

            tasks = [(chunk, graph, visited, lock) for chunk in chunks]
            results = list(executor.map(_process_chunk, tasks))

            next_frontier = [n for local in results for n in local]
            order.extend(next_frontier)
            frontier = next_frontier

    return order


if __name__ == "__main__":
    from graph_gen import generate_graph
    from sequential_bfs import sequential_bfs

    g = generate_graph(200, 500, seed=1)
    seq_result = sequential_bfs(g, 0)
    par_result = parallel_bfs_threading(g, 0, num_workers=4)

    print("Sequential visited:", len(seq_result))
    print("Threaded visited:  ", len(par_result))
    print("Same set of nodes visited:", set(seq_result) == set(par_result))
