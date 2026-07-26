"""
ffd_heuristic.py
First-Fit Decreasing (FFD) heuristic for the Bin Packing Problem.

Items are sorted largest to smallest, then each item is placed in
the first existing bin with enough remaining capacity. If none
fits, a new bin is opened.

FFD is fast (O(n log n) for the sort + O(n * k) for placement,
where k is the number of bins) and gives a proven approximation
guarantee of at most (11/9) * OPT + 1 bins.
"""


class Bin:
    __slots__ = ("capacity", "items", "remaining")

    def __init__(self, capacity):
        self.capacity = capacity
        self.items = []
        self.remaining = capacity

    def add(self, item):
        self.items.append(item)
        self.remaining -= item

    def __repr__(self):
        return f"Bin(items={self.items}, remaining={self.remaining})"


def first_fit_decreasing(items, capacity):
    """items: list of item sizes (all <= capacity).
    Returns a list of Bin objects."""
    bins = []
    for item in sorted(items, reverse=True):
        placed = False
        for b in bins:
            if b.remaining >= item:
                b.add(item)
                placed = True
                break
        if not placed:
            new_bin = Bin(capacity)
            new_bin.add(item)
            bins.append(new_bin)
    return bins


def lower_bound(items, capacity):
    """A simple lower bound on the optimal number of bins: total
    size divided by capacity, rounded up."""
    import math
    return math.ceil(sum(items) / capacity)


if __name__ == "__main__":
    import random

    rng = random.Random(7)
    capacity = 100
    items = [rng.randint(10, 80) for _ in range(30)]

    bins = first_fit_decreasing(items, capacity)
    print(f"Items: {len(items)}, capacity: {capacity}")
    print(f"FFD used {len(bins)} bins (lower bound: {lower_bound(items, capacity)})")
    for i, b in enumerate(bins):
        print(f"  Bin {i+1}: {b.items}  (used {capacity - b.remaining}/{capacity})")
