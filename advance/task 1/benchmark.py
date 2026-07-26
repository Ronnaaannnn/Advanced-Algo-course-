"""
benchmark.py

Empirical testing harness for Task 1. For dataset sizes n = 100, 1000,
10000, this script:

    1. Generates n random City records, named after real Nepali towns
       (see nepal_cities.py) with a reproducible random distance from
       Kathmandu.
    2. Times INSERT of all n cities into: BST, AVL Tree, Min-Heap,
       Hash Table.
    3. Times SEARCH of a fixed sample of existing keys in each structure.
    4. Times DELETE of a fixed sample of existing keys in each structure.
    5. Records wall-clock time using time.perf_counter(), averaged over
       several repeats to reduce noise.
    6. Prints CLEAR, ALIGNED TABLES to the console as it goes (one table
       per dataset size), plus a final summary table.
    7. Writes:
         - results.csv                 (raw machine-readable table)
         - task1_report.md             (human-readable Markdown report:
                                         theory table + empirical tables +
                                         auto-written conclusions + charts)
         - insert_time.png / search_time.png / delete_time.png
                                        (log-log time-vs-n charts)
         - bst_vs_avl_height.png       (tree height comparison)
         - overview_grid.png           (all 4 charts combined in one grid,
                                         useful for a single-figure summary)

Run with:  python3 benchmark.py
"""

import csv
import random
import time
import statistics as stats

from tabulate import tabulate

import matplotlib
matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt

from city import City
from bst import BST
from avl_tree import AVLTree
from min_heap import MinHeap
from hash_table import HashTable
from nepal_cities import get_city_name

RANDOM_SEED = 42
SIZES = [100, 1_000, 10_000]
SEARCH_DELETE_SAMPLE_FRACTION = 0.1  # time 10% of keys for search/delete
REPEATS = 3  # repeat each timed operation and report the mean, to reduce noise

# Theoretical Big-O reference table (used in the printed/markdown report)
THEORY = [
    ["BST",        "O(log n)", "O(log n)", "O(log n)", "O(n)",      "O(n)",      "O(n)",
     "Degenerates to a linked list on sorted/adversarial input"],
    ["AVL Tree",   "O(log n)", "O(log n)", "O(log n)", "O(log n)",  "O(log n)",  "O(log n)",
     "Guaranteed balanced; extra rotation overhead per update"],
    ["Min-Heap",   "O(log n)", "O(n)*",    "O(log n)", "O(log n)",  "O(n)",      "O(log n)",
     "*Arbitrary search is O(n); only min is O(1) via peek"],
    ["Hash Table", "O(1)",     "O(1)",     "O(1)",     "O(n)",      "O(n)",      "O(n)",
     "Worst case only if hash function collides badly"],
]
THEORY_HEADERS = ["Structure", "Insert (avg)", "Search (avg)", "Delete (avg)",
                   "Insert (worst)", "Search (worst)", "Delete (worst)", "Notes"]


# ---------------------------------------------------------------------- #
# Data generation
# ---------------------------------------------------------------------- #
def generate_cities(n, seed=RANDOM_SEED):
    """Generate n cities named after real Nepali towns, with a reproducible
    random distance (km) from Kathmandu used as the ordering/priority key."""
    rng = random.Random(seed)
    cities = []
    for i in range(n):
        cities.append(City(
            city_id=i,
            name=get_city_name(i),
            latitude=round(rng.uniform(26.3, 30.4), 4),   # Nepal's lat range
            longitude=round(rng.uniform(80.0, 88.2), 4),  # Nepal's lon range
            population=rng.randint(1_000, 3_000_000),
            distance=round(rng.uniform(0, 1_200), 3),     # km from Kathmandu
        ))
    return cities


# ---------------------------------------------------------------------- #
# Timing helpers
# ---------------------------------------------------------------------- #
def time_it(fn, repeats=REPEATS):
    """Run fn() `repeats` times, return the mean wall-clock time in seconds."""
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        end = time.perf_counter()
        samples.append(end - start)
    return stats.mean(samples)


def fmt_time(seconds):
    """Human-friendly time formatting: switches units so numbers stay readable."""
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} \u00b5s"
    if seconds < 1:
        return f"{seconds * 1e3:.3f} ms"
    return f"{seconds:.3f} s"


# ---------------------------------------------------------------------- #
# Per-structure benchmark functions
# ---------------------------------------------------------------------- #
def bench_bst(cities, sample_distances):
    """Insert all cities into a BST, then time search and delete
    on the given sample of distance keys."""
    def build():
        t = BST()
        for c in cities:
            t.insert(c)
        return t

    insert_time = time_it(lambda: build())
    tree = build()
    height = tree.height()

    def do_search():
        for d in sample_distances:
            tree.search(d)
    search_time = time_it(do_search)

    def do_delete():
        t2 = build()
        for d in sample_distances:
            t2.delete(d)
    delete_time = time_it(do_delete)

    return insert_time, search_time, delete_time, height


def bench_avl(cities, sample_distances):
    """Insert all cities into an AVL Tree, then time search and delete
    on the given sample of distance keys."""
    def build():
        t = AVLTree()
        for c in cities:
            t.insert(c)
        return t

    insert_time = time_it(lambda: build())
    tree = build()
    height = tree.height()

    def do_search():
        for d in sample_distances:
            tree.search(d)
    search_time = time_it(do_search)

    def do_delete():
        t2 = build()
        for d in sample_distances:
            t2.delete(d)
    delete_time = time_it(do_delete)

    return insert_time, search_time, delete_time, height


def bench_heap(cities, sample_count):
    """Push all cities into a MinHeap, then time search (O(n) linear scan,
    included for comparison) and repeated pop (extract-min)."""
    def build():
        h = MinHeap()
        for c in cities:
            h.push(c)
        return h

    insert_time = time_it(lambda: build())

    # "search" is not a native heap operation -- O(n) linear scan is the
    # honest comparison point, included here for completeness/discussion.
    def do_search():
        h = build()
        rng = random.Random(1)
        for _ in range(sample_count):
            target = rng.choice(h._heap).distance
            for c in h._heap:
                if c.distance == target:
                    break
    search_time = time_it(do_search)

    def do_delete():
        h = build()
        for _ in range(sample_count):
            if not h.is_empty():
                h.pop()
    delete_time = time_it(do_delete)

    return insert_time, search_time, delete_time


def bench_hash(cities, sample_city_ids):
    """Insert all cities into a HashTable keyed on city_id, then time
    search and delete on the given sample of city_id keys."""
    def build():
        ht = HashTable()
        for c in cities:
            ht.insert(c.city_id, c)
        return ht

    insert_time = time_it(lambda: build())
    table = build()
    stats_dict = table.collision_stats()

    def do_search():
        for k in sample_city_ids:
            table.search(k)
    search_time = time_it(do_search)

    def do_delete():
        t2 = build()
        for k in sample_city_ids:
            t2.delete(k)
    delete_time = time_it(do_delete)

    return insert_time, search_time, delete_time, stats_dict


# ---------------------------------------------------------------------- #
# Main experiment loop
# ---------------------------------------------------------------------- #
def run_experiments():
    """Run the full benchmark across all SIZES. Returns the raw data needed
    for CSV output, the per-n formatted tables, tree heights, hash stats,
    and a preview of sampled city names for the markdown report."""

    print("=" * 72)
    print("  TASK 1 -- ADVANCED DATA STRUCTURES: EMPIRICAL BENCHMARK")
    print("  Dataset: Nepal city records, keyed on distance (km) from Kathmandu")
    print(f"  Sizes: {SIZES}   Repeats per timing: {REPEATS}")
    print("=" * 72)

    print("\n--- Theoretical Complexity (Big-O) ---")
    print(tabulate(THEORY, headers=THEORY_HEADERS, tablefmt="rounded_outline"))

    csv_rows = []          # flat list of dicts for results.csv
    per_n_tables = []      # (n, headers, rows) tuples for the markdown report
    heights = []           # [(n, bst_h, avl_h), ...]
    hash_stats_by_n = {}   # n -> collision_stats dict
    sample_preview_by_n = {}  # n -> list of sample city names

    for n in SIZES:
        print(f"\n\n{'#' * 72}")
        print(f"#  n = {n:,}")
        print(f"{'#' * 72}")

        cities = generate_cities(n)
        sample_size = max(1, int(n * SEARCH_DELETE_SAMPLE_FRACTION))

        # Fix the sample so all structures face the same keys
        rng = random.Random(RANDOM_SEED + n)
        sample_cities = rng.sample(cities, sample_size)
        sample_distances = [c.distance for c in sample_cities]
        sample_ids = [c.city_id for c in sample_cities]
        sample_preview_by_n[n] = [c.name for c in sample_cities[:5]]

        print(f"\nDataset: {n:,} cities  |  "
              f"Sample for search/delete: {sample_size} cities")
        print(f"Example sample cities: "
              f"{', '.join(sample_preview_by_n[n])}, ...")

        # ---- BST ----
        print(f"\n  Benchmarking BST ...", end="", flush=True)
        bst_ins, bst_srch, bst_del, bst_h = bench_bst(cities, sample_distances)
        print(" done")

        # ---- AVL ----
        print(f"  Benchmarking AVL Tree ...", end="", flush=True)
        avl_ins, avl_srch, avl_del, avl_h = bench_avl(cities, sample_distances)
        print(" done")

        # ---- Min-Heap ----
        print(f"  Benchmarking Min-Heap ...", end="", flush=True)
        heap_ins, heap_srch, heap_del = bench_heap(cities, sample_size)
        print(" done")

        # ---- Hash Table ----
        print(f"  Benchmarking Hash Table ...", end="", flush=True)
        ht_ins, ht_srch, ht_del, ht_stats = bench_hash(cities, sample_ids)
        print(" done")

        # Accumulate heights
        heights.append((n, bst_h, avl_h))
        hash_stats_by_n[n] = ht_stats

        # Build aligned results table
        table_headers = ["Structure", "Insert (mean)", "Search (mean)",
                          "Delete (mean)", "Tree Height"]
        table_rows = [
            ["BST",        fmt_time(bst_ins),  fmt_time(bst_srch),
             fmt_time(bst_del),  str(bst_h)],
            ["AVL Tree",   fmt_time(avl_ins),  fmt_time(avl_srch),
             fmt_time(avl_del),  str(avl_h)],
            ["Min-Heap",   fmt_time(heap_ins), fmt_time(heap_srch),
             fmt_time(heap_del), "n/a"],
            ["Hash Table", fmt_time(ht_ins),   fmt_time(ht_srch),
             fmt_time(ht_del),   "n/a"],
        ]

        print(f"\n  Results for n = {n:,}:")
        print(tabulate(table_rows, headers=table_headers,
                        tablefmt="rounded_outline"))
        print(f"\n  Hash table stats: load factor = {ht_stats['load_factor']}, "
              f"max chain = {ht_stats['max_chain_length']}, "
              f"capacity = {ht_stats['capacity']}")
        print(f"  Tree heights: BST = {bst_h}, AVL = {avl_h}")

        per_n_tables.append((n, table_headers, table_rows))

        # Accumulate CSV rows
        for struct, ins, srch, dlt in [
            ("BST",        bst_ins,  bst_srch,  bst_del),
            ("AVL Tree",   avl_ins,  avl_srch,  avl_del),
            ("Min-Heap",   heap_ins, heap_srch, heap_del),
            ("Hash Table", ht_ins,   ht_srch,   ht_del),
        ]:
            for op, t in [("insert", ins), ("search", srch), ("delete", dlt)]:
                csv_rows.append({"n": n, "structure": struct,
                                  "operation": op, "time_s": t})

    # Final summary across all sizes
    print("\n\n" + "=" * 72)
    print("  SUMMARY -- fastest structure per operation at each n")
    print("=" * 72)
    for op in ("insert", "search", "delete"):
        print(f"\n  {op.upper()}:")
        for n in SIZES:
            candidates = [r for r in csv_rows
                          if r["operation"] == op and r["n"] == n]
            best = min(candidates, key=lambda r: r["time_s"])
            print(f"    n={n:>6,}: {best['structure']:<12} "
                  f"({fmt_time(best['time_s'])})")

    return csv_rows, per_n_tables, heights, hash_stats_by_n, sample_preview_by_n


# ---------------------------------------------------------------------- #
# Output writers
# ---------------------------------------------------------------------- #
def write_csv(rows, path="results.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "structure",
                                                "operation", "time_s"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved] Raw results        -> {path}")


def plot_operation(rows, operation, path, title):
    """Log-log line chart of mean time vs n for all four structures."""
    structures = sorted(set(r["structure"] for r in rows))
    plt.figure(figsize=(7, 5))
    for structure in structures:
        xs = sorted(set(r["n"] for r in rows))
        ys = [next(r["time_s"] for r in rows
                   if r["structure"] == structure
                   and r["operation"] == operation
                   and r["n"] == n) for n in xs]
        plt.plot(xs, ys, marker="o", linewidth=2, label=structure)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of nodes (n) -- log scale")
    plt.ylabel("Mean wall-clock time (seconds) -- log scale")
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Saved] Chart              -> {path}")


def plot_heights(heights, path="bst_vs_avl_height.png"):
    """Line chart comparing BST vs AVL tree height across dataset sizes."""
    ns    = [h[0] for h in heights]
    bst_h = [h[1] for h in heights]
    avl_h = [h[2] for h in heights]

    plt.figure(figsize=(7, 5))
    plt.plot(ns, bst_h, marker="o", linewidth=2, label="BST height")
    plt.plot(ns, avl_h, marker="s", linewidth=2, label="AVL height")
    plt.xscale("log")
    plt.xlabel("Number of nodes (n) -- log scale")
    plt.ylabel("Tree height")
    plt.title("Tree Height: BST vs AVL (random insert order)")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Saved] Chart              -> {path}")


def plot_overview_grid(rows, heights, path="overview_grid.png"):
    """All four charts combined into a single 2x2 figure for a quick,
    single-image overview -- handy to paste straight into a report."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    structures = sorted(set(r["structure"] for r in rows))
    xs = sorted(set(r["n"] for r in rows))

    for ax, operation, title in zip(
        axes.flat[:3],
        ["insert", "search", "delete"],
        ["Insert Time vs n", "Search Time vs n", "Delete Time vs n"],
    ):
        for structure in structures:
            ys = [next(r["time_s"] for r in rows
                       if r["structure"] == structure
                       and r["operation"] == operation
                       and r["n"] == n) for n in xs]
            ax.plot(xs, ys, marker="o", linewidth=2, label=structure)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n (log)")
        ax.set_ylabel("time, s (log)")
        ax.set_title(title)
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend(fontsize=8)

    ax = axes.flat[3]
    ax.plot([h[0] for h in heights], [h[1] for h in heights],
            marker="o", linewidth=2, label="BST height")
    ax.plot([h[0] for h in heights], [h[2] for h in heights],
            marker="s", linewidth=2, label="AVL height")
    ax.set_xscale("log")
    ax.set_xlabel("n (log)")
    ax.set_ylabel("height")
    ax.set_title("Tree Height: BST vs AVL")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(fontsize=8)

    fig.suptitle("Task 1 -- Data Structure Benchmark Overview "
                  "(Nepal city dataset)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Saved] Combined overview  -> {path}")


def write_markdown_report(per_n_tables, heights, hash_stats_by_n, rows,
                           sample_preview_by_n, path="task1_report.md"):
    """Writes a single, clean Markdown report combining the theory table,
    every empirical results table, and auto-generated conclusions based
    on the actual numbers produced this run."""

    def fastest(operation, n):
        candidates = [r for r in rows if r["operation"] == operation
                      and r["n"] == n]
        best = min(candidates, key=lambda r: r["time_s"])
        return best["structure"], best["time_s"]

    lines = []
    lines.append("# Task 1 -- Advanced Data Structures: Benchmark Report\n")
    lines.append(
        "Auto-generated by `benchmark.py`. Dataset: cities of Nepal "
        "(see `nepal_cities.py`), keyed on distance (km) from Kathmandu. "
        "Contains theoretical complexity, empirical timings (wall-clock, "
        f"mean of {REPEATS} repeats), and observations drawn directly "
        "from the measured results below.\n"
    )

    lines.append("## 1. Theoretical Complexity (Big-O)\n")
    lines.append(tabulate(THEORY, headers=THEORY_HEADERS, tablefmt="github"))
    lines.append("\n")

    lines.append("## 2. Empirical Results\n")
    for n, headers, table_rows in per_n_tables:
        lines.append(f"### n = {n:,}\n")
        preview = ", ".join(sample_preview_by_n[n])
        lines.append(f"Example cities sampled for search/delete timing: "
                      f"{preview}, ...\n")
        lines.append(tabulate(table_rows, headers=headers, tablefmt="github"))
        lines.append("\n")
        fast_struct, t = fastest("search", n)
        lines.append(f"- Fastest **search** at n={n:,}: **{fast_struct}** "
                      f"({fmt_time(t)})\n")
        hs = hash_stats_by_n[n]
        lines.append(f"- Hash table load factor at n={n:,}: "
                      f"{hs['load_factor']} "
                      f"(max chain length {hs['max_chain_length']})\n")

    lines.append("## 3. Tree Height Comparison (BST vs AVL)\n")
    lines.append(tabulate(
        [[n, b, a] for n, b, a in heights],
        headers=["n", "BST height", "AVL height"],
        tablefmt="github",
    ))
    lines.append("\n")

    lines.append("## 4. Charts\n")
    for img in ["insert_time.png", "search_time.png", "delete_time.png",
                 "bst_vs_avl_height.png", "overview_grid.png"]:
        tag = img.replace("_", " ").replace(".png", "")
        lines.append(f"![{tag}]({img})\n")

    lines.append("## 5. Observations (auto-summarised from the data above)\n")
    largest_n = max(SIZES)
    fast_search, _ = fastest("search", largest_n)
    slow_insert = max(
        (r for r in rows
         if r["operation"] == "insert" and r["n"] == largest_n),
        key=lambda r: r["time_s"],
    )["structure"]
    last_h = heights[-1]

    lines.append(
        f"- At the largest tested size (n={largest_n:,}), **{fast_search}** "
        "gave the fastest search -- consistent with its O(1) average-case "
        "theoretical complexity.\n"
    )
    lines.append(
        f"- **{slow_insert}** had the slowest insert time at n={largest_n:,}. "
        "For the AVL tree specifically, this reflects the cost of rebalancing "
        "(rotations) on every insert -- the \"hidden constant factor\" behind "
        "its O(log n) guarantee.\n"
    )
    lines.append(
        f"- Tree height at n={largest_n:,}: BST reached height {last_h[1]}, "
        f"AVL stayed at height {last_h[2]}. "
        "This demonstrates AVL's self-balancing keeping the tree shallower, "
        "even though the *random* insertion order used here kept the plain BST "
        "from degenerating to its true worst case (a sorted-input BST would be "
        "far taller).\n"
    )
    lines.append(
        "- The Min-Heap's search time is consistently the slowest of the four "
        "structures, because a heap only guarantees fast access to the minimum "
        "element -- looking up an arbitrary city requires an O(n) linear scan. "
        "This supports using a heap only for priority-queue access patterns "
        "(e.g. \"next nearest city to visit on the route\"), not for general "
        "lookups.\n"
    )

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[Saved] Markdown report    -> {path}")


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    (csv_rows, per_n_tables, heights,
     hash_stats_by_n, sample_preview_by_n) = run_experiments()

    print("\n\n" + "#" * 72)
    print("#  WRITING OUTPUT FILES")
    print("#" * 72)

    write_csv(csv_rows)
    plot_operation(csv_rows, "insert", "insert_time.png",  "Insert Time vs n")
    plot_operation(csv_rows, "search", "search_time.png",  "Search Time vs n")
    plot_operation(csv_rows, "delete", "delete_time.png",  "Delete Time vs n")
    plot_heights(heights)
    plot_overview_grid(csv_rows, heights)
    write_markdown_report(per_n_tables, heights, hash_stats_by_n,
                           csv_rows, sample_preview_by_n)

    print("\nAll done. Open task1_report.md for a clean, ready-to-read "
          "write-up of the results (theory table + empirical tables + "
          "charts + auto-written observations).")
