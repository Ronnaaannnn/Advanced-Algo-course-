"""
knights_tour.py
Knight's Tour: find a sequence of knight moves that visits every
square of an n x n board exactly once, using backtracking.

Two solvers:
    solve_naive(n)        -> plain backtracking, tries moves in a
                              fixed order and backtracks on dead ends.
                              Infeasible beyond ~6x6 due to the
                              O(8^(n^2)) worst case branching factor.
    solve_warnsdorff(n)   -> backtracking guided by Warnsdorff's rule
                              (always try the move leading to the
                              square with the fewest onward moves
                              first). Empirically near O(n^2).
"""

MOVES = [
    (2, 1), (1, 2), (-1, 2), (-2, 1),
    (-2, -1), (-1, -2), (1, -2), (2, -1),
]


def _in_bounds(n, r, c):
    return 0 <= r < n and 0 <= c < n


def solve_naive(n, start=(0, 0)):
    board = [[-1] * n for _ in range(n)]
    board[start[0]][start[1]] = 0

    def backtrack(r, c, move_count):
        if move_count == n * n:
            return True
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if _in_bounds(n, nr, nc) and board[nr][nc] == -1:
                board[nr][nc] = move_count
                if backtrack(nr, nc, move_count + 1):
                    return True
                board[nr][nc] = -1  # backtrack
        return False

    success = backtrack(start[0], start[1], 1)
    return board if success else None


def _count_onward_moves(board, n, r, c):
    count = 0
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if _in_bounds(n, nr, nc) and board[nr][nc] == -1:
            count += 1
    return count


def solve_warnsdorff(n, start=(0, 0)):
    board = [[-1] * n for _ in range(n)]
    board[start[0]][start[1]] = 0

    def backtrack(r, c, move_count):
        if move_count == n * n:
            return True

        candidates = []
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if _in_bounds(n, nr, nc) and board[nr][nc] == -1:
                degree = _count_onward_moves(board, n, nr, nc)
                candidates.append((degree, nr, nc))

        # Try the square with the fewest onward moves first
        candidates.sort(key=lambda t: t[0])

        for _, nr, nc in candidates:
            board[nr][nc] = move_count
            if backtrack(nr, nc, move_count + 1):
                return True
            board[nr][nc] = -1  # backtrack

        return False

    success = backtrack(start[0], start[1], 1)
    return board if success else None


def print_board(board):
    if board is None:
        print("No solution found.")
        return
    n = len(board)
    width = len(str(n * n - 1))
    for row in board:
        print(" ".join(str(v).rjust(width) for v in row))


if __name__ == "__main__":
    print("Naive backtracking, 5x5:")
    print_board(solve_naive(5))

    print("\nWarnsdorff's heuristic, 8x8:")
    print_board(solve_warnsdorff(8))
