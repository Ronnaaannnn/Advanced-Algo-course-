"""
greedy_platforms.py
Minimum Number of Platforms: given train arrival and departure
times, find the minimum number of platforms needed so no two
trains occupy a platform simultaneously.

Approach: sort arrivals and departures separately, then sweep with
two pointers, incrementing a counter on each arrival and
decrementing on each departure whose time has passed. The maximum
value the counter reaches is the answer. This is optimal because
that maximum equals the largest number of trains present at any
single instant.

Time complexity: O(n log n) for sorting, O(n) for the sweep.
"""


def min_platforms(arrivals, departures):
    """arrivals, departures: lists of times (same units, e.g. HHMM ints).
    Returns (min_platforms_needed, timeline) where timeline is a list of
    (time, platforms_in_use) snapshots useful for plotting."""
    if len(arrivals) != len(departures):
        raise ValueError("arrivals and departures must be the same length")

    arr = sorted(arrivals)
    dep = sorted(departures)

    n = len(arr)
    i = j = 0
    current = 0
    max_platforms = 0
    timeline = []

    while i < n and j < n:
        if arr[i] <= dep[j]:
            current += 1
            max_platforms = max(max_platforms, current)
            timeline.append((arr[i], current))
            i += 1
        else:
            current -= 1
            timeline.append((dep[j], current))
            j += 1

    # Any remaining departures just wind the count down
    while j < n:
        current -= 1
        timeline.append((dep[j], current))
        j += 1

    return max_platforms, timeline


def assign_platforms(arrivals, departures, train_ids=None):
    """Greedily assigns an actual platform number to each train,
    reusing platforms as soon as they free up. Returns a dict
    train_id -> platform_number."""
    n = len(arrivals)
    if train_ids is None:
        train_ids = [f"T{i+1}" for i in range(n)]

    trains = sorted(zip(arrivals, departures, train_ids), key=lambda t: t[0])
    free_platforms = []   # min-heap of (departure_time, platform_no) - simple list is fine here
    assignment = {}
    next_platform = 1
    busy = []  # list of (departure_time, platform_no) currently in use

    for arr_t, dep_t, tid in trains:
        # free up any platform whose train has already departed
        busy.sort()
        while busy and busy[0][0] <= arr_t:
            free_platforms.append(busy.pop(0)[1])

        if free_platforms:
            platform = free_platforms.pop()
        else:
            platform = next_platform
            next_platform += 1

        assignment[tid] = platform
        busy.append((dep_t, platform))

    return assignment


if __name__ == "__main__":
    # Example: HHMM-style times
    arrivals =   [900, 940, 950, 1100, 1500, 1800]
    departures = [910, 1200, 1120, 1130, 1900, 2000]
    ids = ["T1", "T2", "T3", "T4", "T5", "T6"]

    needed, timeline = min_platforms(arrivals, departures)
    print("Minimum platforms required:", needed)

    assignment = assign_platforms(arrivals, departures, ids)
    print("Platform assignment:", assignment)
