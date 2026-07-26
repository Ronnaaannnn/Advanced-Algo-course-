"""
simulated_annealing.py
Simulated Annealing (SA) heuristic for the Bin Packing Problem.

Starts from an FFD solution and repeatedly perturbs it (moving or
swapping an item between bins), accepting improving moves always
and worsening moves with probability exp(-delta / T). As the
temperature T cools, the search converges toward a strong solution.

Cost function: primarily the number of bins used, with a small
penalty for wasted space to encourage tighter packing even when
the bin count doesn't change.
"""

import math
import random

from ffd_heuristic import first_fit_decreasing, Bin


def _cost(bins, capacity):
    """Lower is better. Dominant term = number of bins; a small
    penalty for wasted space breaks ties toward tighter packing."""
    waste_penalty = sum(b.remaining for b in bins) / (capacity * max(len(bins), 1))
    return len(bins) + 0.01 * waste_penalty


def _clone_bins(bins, capacity):
    new_bins = []
    for b in bins:
        nb = Bin(capacity)
        for item in b.items:
            nb.add(item)
        new_bins.append(nb)
    return new_bins


def _remove_empty(bins):
    return [b for b in bins if b.items]


def _perturb(bins, capacity, rng):
    """Move a random item from one bin to another (or a new bin),
    or swap two items between two bins."""
    bins = _clone_bins(bins, capacity)
    bins = _remove_empty(bins)
    if len(bins) < 2:
        return bins

    if rng.random() < 0.5:
        # Move a random item to a different bin (or new bin)
        src = rng.randrange(len(bins))
        if not bins[src].items:
            return bins
        item_idx = rng.randrange(len(bins[src].items))
        item = bins[src].items.pop(item_idx)
        bins[src].remaining += item

        # try a random destination bin that fits it, else open new bin
        candidates = [i for i, b in enumerate(bins) if i != src and b.remaining >= item]
        if candidates:
            dst = rng.choice(candidates)
            bins[dst].add(item)
        else:
            nb = Bin(capacity)
            nb.add(item)
            bins.append(nb)
    else:
        # Swap two items between two random bins if it keeps both feasible
        if len(bins) < 2:
            return bins
        i, j = rng.sample(range(len(bins)), 2)
        if not bins[i].items or not bins[j].items:
            return bins
        ii = rng.randrange(len(bins[i].items))
        jj = rng.randrange(len(bins[j].items))
        item_i, item_j = bins[i].items[ii], bins[j].items[jj]

        new_remaining_i = bins[i].remaining + item_i - item_j
        new_remaining_j = bins[j].remaining + item_j - item_i
        if new_remaining_i >= 0 and new_remaining_j >= 0:
            bins[i].items[ii], bins[j].items[jj] = item_j, item_i
            bins[i].remaining = new_remaining_i
            bins[j].remaining = new_remaining_j

    return _remove_empty(bins)


def simulated_annealing(items, capacity, t_start=10.0, t_min=0.01,
                         cooling_rate=0.995, iterations=20000, seed=None):
    rng = random.Random(seed)

    current = first_fit_decreasing(items, capacity)
    current_cost = _cost(current, capacity)
    best, best_cost = current, current_cost

    t = t_start
    it = 0
    while t > t_min and it < iterations:
        neighbour = _perturb(current, capacity, rng)
        neighbour_cost = _cost(neighbour, capacity)
        delta = neighbour_cost - current_cost

        if delta < 0 or rng.random() < math.exp(-delta / t):
            current, current_cost = neighbour, neighbour_cost
            if current_cost < best_cost:
                best, best_cost = current, current_cost

        t *= cooling_rate
        it += 1

    return best


if __name__ == "__main__":
    from ffd_heuristic import lower_bound

    rng = random.Random(7)
    capacity = 100
    items = [rng.randint(10, 80) for _ in range(30)]

    ffd_bins = first_fit_decreasing(items, capacity)
    sa_bins = simulated_annealing(items, capacity, seed=1)

    print(f"Lower bound: {lower_bound(items, capacity)}")
    print(f"FFD bins used: {len(ffd_bins)}")
    print(f"SA bins used:  {len(sa_bins)}")
