"""
sequential_bfs.py
Standard single-threaded Breadth-First Search. Runs in O(V + E)
time and serves as the baseline for comparing threaded and
multiprocessing parallel versions.
"""

from collections import deque


def sequential_bfs(graph, source):
    visited = {source}
    queue = deque([source])
    order = []

    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbour in graph[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)

    return order


if __name__ == "__main__":
    from graph_gen import generate_graph

    g = generate_graph(20, 40, seed=1)
    result = sequential_bfs(g, 0)
    print("Visit order:", result)
    print("Total visited:", len(result))
