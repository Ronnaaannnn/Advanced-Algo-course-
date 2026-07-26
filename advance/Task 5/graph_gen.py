"""
graph_gen.py
Generates a random undirected graph (as an adjacency list) for
benchmarking sequential vs parallel BFS implementations.
"""

import random


def generate_graph(num_vertices, num_edges, seed=0):
    """Returns an adjacency list: dict[int] -> list[int].
    Guarantees the graph is connected by first wiring a random
    spanning path, then adding extra random edges."""
    rng = random.Random(seed)
    adj = {v: set() for v in range(num_vertices)}

    # Spanning path so the graph is connected (needed for meaningful BFS)
    order = list(range(num_vertices))
    rng.shuffle(order)
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        adj[a].add(b)
        adj[b].add(a)

    edges_so_far = num_vertices - 1
    attempts = 0
    max_attempts = num_edges * 10

    while edges_so_far < num_edges and attempts < max_attempts:
        a = rng.randrange(num_vertices)
        b = rng.randrange(num_vertices)
        attempts += 1
        if a != b and b not in adj[a]:
            adj[a].add(b)
            adj[b].add(a)
            edges_so_far += 1

    return {v: list(neighbours) for v, neighbours in adj.items()}


if __name__ == "__main__":
    g = generate_graph(10, 20, seed=1)
    for v, neighbours in g.items():
        print(v, "->", neighbours)
