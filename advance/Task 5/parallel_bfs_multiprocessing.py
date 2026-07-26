"""
parallel_bfs_multiprocessing.py
Level-synchronous parallel BFS using Python's multiprocessing
module. Each level (frontier) is split into chunks and given to a
pool of worker processes, which each return the raw neighbour
lists for their chunk.

The graph is sent to each worker exactly once via a Pool
initializer (stored as a module-level global in the worker
process), rather than being re-pickled and re-sent on every single
task. This is essential: on a graph with tens of thousands of
vertices, re-pickling the whole adjacency list on every chunk would
completely dominate runtime and hide any real parallel speed-up.

Because each process has its own interpreter, this version avoids
the GIL and can achieve genuine parallel speed-up on CPU-bound
work, at the cost of process-creation and inter-process
communication overhead.
"""

from multiprocessing import Pool

_worker_graph = None  # set once per worker process via the initializer


def _init_worker(graph):
    global _worker_graph
    _worker_graph = graph


def _collect_neighbours(chunk):
    result = []
    for node in chunk:
        result.extend(_worker_graph[node])
    return result


def parallel_bfs_multiprocessing(graph, source, num_workers=4):
    visited = {source}
    frontier = [source]
    order = [source]

    with Pool(processes=num_workers, initializer=_init_worker, initargs=(graph,)) as pool:
        while frontier:
            chunk_size = max(1, len(frontier) // num_workers)
            chunks = [frontier[i:i + chunk_size] for i in range(0, len(frontier), chunk_size)]

            results = pool.map(_collect_neighbours, chunks)

            next_frontier = []
            for neighbour_list in results:
                for neighbour in neighbour_list:
                    if neighbour not in visited:   # merge / dedup barrier
                        visited.add(neighbour)
                        next_frontier.append(neighbour)

            order.extend(next_frontier)
            frontier = next_frontier

    return order


if __name__ == "__main__":
    from graph_gen import generate_graph
    from sequential_bfs import sequential_bfs

    g = generate_graph(200, 500, seed=1)
    seq_result = sequential_bfs(g, 0)
    par_result = parallel_bfs_multiprocessing(g, 0, num_workers=4)

    print("Sequential visited:", len(seq_result))
    print("Multiprocessing visited:", len(par_result))
    print("Same set of nodes visited:", set(seq_result) == set(par_result))
