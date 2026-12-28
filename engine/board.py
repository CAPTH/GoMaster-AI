"""Go board representation and rules (captures, suicide, simple ko, area score)."""

from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2

COLS = "ABCDEFGHJKLMNOPQRST"  # Standard SGF column letters: I is skipped


def coord_to_sgf(x: int, y: int, size: int) -> str:
    """Convert 0-based (x=col, y=row from top) to SGF coordinate like 'D4'."""
    return f"{COLS[x]}{size - y}"


def sgf_to_coord(sgf: str, size: int) -> tuple[int, int]:
    """Convert SGF coordinate like 'D4' to 0-based (x, y)."""
    col = COLS.index(sgf[0].upper())
    row = size - int(sgf[1:])
    return col, row


SGF_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def coord_to_sgf_ff(x: int, y: int, size: int) -> str:
    """Standard SGF FF[4] coordinate: lowercase letters a..s for both col and row."""
    return f"{SGF_LETTERS[x]}{SGF_LETTERS[y]}"


def sgf_ff_to_coord(sgf: str) -> tuple[int, int]:
    """Parse standard SGF FF[4] coordinate like 'pd' to 0-based (x, y)."""
    return SGF_LETTERS.index(sgf[0].lower()), SGF_LETTERS.index(sgf[1].lower())


def opponent(color: int) -> int:
    return WHITE if color == BLACK else BLACK


class Board:
    def __init__(self, size: int = 19, grid: Optional[np.ndarray] = None, komi: float = 6.5):
        if size not in (9, 13, 19):
            raise ValueError("Board size must be 9, 13 or 19")
        self.size = size
        self.komi = komi
        self.grid = np.zeros((size, size), dtype=np.int8) if grid is None else grid.astype(np.int8).copy()
        self.captures = {BLACK: 0, WHITE: 0}  # stones captured BY this color
        self.ko: Optional[tuple[int, int]] = None  # forbidden immediate recapture point
        self.last_move: Optional[tuple[int, int]] = None

    @classmethod
    def from_matrix(cls, matrix: Iterable[Iterable[int]], komi: float = 6.5) -> "Board":
        arr = np.asarray(list(matrix), dtype=np.int8)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("Board matrix must be square")
        board = cls(int(arr.shape[0]), arr, komi)
        board.ko = None
        return board

    def clone(self) -> "Board":
        b = Board(self.size, self.grid, self.komi)
        b.captures = dict(self.captures)
        b.ko = self.ko
        b.last_move = self.last_move
        return b

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def neighbors(self, x: int, y: int) -> list[tuple[int, int]]:
        out = []
        if x > 0:
            out.append((x - 1, y))
        if x + 1 < self.size:
            out.append((x + 1, y))
        if y > 0:
            out.append((x, y - 1))
        if y + 1 < self.size:
            out.append((x, y + 1))
        return out

    def group_and_liberties(self, x: int, y: int) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        color = int(self.grid[y, x])
        if color == EMPTY:
            return set(), set()
        stones = {(x, y)}
        libs: set[tuple[int, int]] = set()
        q = deque([(x, y)])
        while q:
            cx, cy = q.popleft()
            for nx, ny in self.neighbors(cx, cy):
                v = int(self.grid[ny, nx])
                if v == EMPTY:
                    libs.add((nx, ny))
                elif v == color and (nx, ny) not in stones:
                    stones.add((nx, ny))
                    q.append((nx, ny))
        return stones, libs

    def _try_play(self, x: int, y: int, color: int) -> Optional[tuple[list[tuple[int, int]], Optional[tuple[int, int]]]]:
        """Return (captured points, new ko point) if legal, else None."""
        if not self.in_bounds(x, y) or self.grid[y, x] != EMPTY:
            return None
        if self.ko == (x, y):
            return None
        enemy = opponent(color)
        self.grid[y, x] = color
        captured: list[tuple[int, int]] = []
        for nx, ny in self.neighbors(x, y):
            if self.grid[ny, nx] == enemy:
                stones, libs = self.group_and_liberties(nx, ny)
                if not libs:
                    for px, py in stones:
                        self.grid[py, px] = EMPTY
                        captured.append((px, py))
        _, own_libs = self.group_and_liberties(x, y)
        if not own_libs:  # suicide
            self.grid[y, x] = EMPTY
            for px, py in captured:
                self.grid[py, px] = enemy
            return None
        new_ko = None
        if len(captured) == 1:
            cx, cy = captured[0]
            stones, libs = self.group_and_liberties(x, y)
            if len(stones) == 1 and len(libs) == 1 and libs == {(cx, cy)}:
                new_ko = (cx, cy)
        return captured, new_ko

    def is_legal(self, x: int, y: int, color: int) -> bool:
        """Non-mutating legality test without copying the whole board."""
        if not self.in_bounds(x, y) or self.grid[y, x] != EMPTY or self.ko == (x, y):
            return False
        enemy = opponent(color)
        self.grid[y, x] = color
        captured: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for nx, ny in self.neighbors(x, y):
            if self.grid[ny, nx] == enemy and (nx, ny) not in seen:
                stones, libs = self.group_and_liberties(nx, ny)
                seen.update(stones)
                if not libs:
                    captured.extend(stones)
        for px, py in captured:
            self.grid[py, px] = EMPTY
        _, own_libs = self.group_and_liberties(x, y)
        for px, py in captured:
            self.grid[py, px] = enemy
        self.grid[y, x] = EMPTY
        return bool(own_libs)

    def play(self, x: int, y: int, color: int) -> bool:
        res = self._try_play(x, y, color)
        if res is None:
            return False
        captured, new_ko = res
        self.captures[color] += len(captured)
        self.ko = new_ko
        self.last_move = (x, y)
        return True

    def legal_moves(self, color: int) -> list[tuple[int, int]]:
        moves = []
        for y in range(self.size):
            for x in range(self.size):
                if self.grid[y, x] == EMPTY and self.is_legal(x, y, color):
                    moves.append((x, y))
        return moves

    def stone_counts(self) -> tuple[int, int]:
        return int(np.count_nonzero(self.grid == BLACK)), int(np.count_nonzero(self.grid == WHITE))

    def to_matrix(self) -> np.ndarray:
        return self.grid.copy()

    def area_score(self) -> tuple[float, float]:
        """Chinese-style area score estimate (stones + surrounded empty points)."""
        n = self.size
        visited = np.zeros((n, n), dtype=bool)
        black = int(np.count_nonzero(self.grid == BLACK))
        white = int(np.count_nonzero(self.grid == WHITE))
        for y in range(n):
            for x in range(n):
                if visited[y, x] or self.grid[y, x] != EMPTY:
                    continue
                region = []
                q = deque([(x, y)])
                visited[y, x] = True
                touches_b = touches_w = False
                while q:
                    cx, cy = q.popleft()
                    region.append((cx, cy))
                    for nx, ny in self.neighbors(cx, cy):
                        v = int(self.grid[ny, nx])
                        if v == BLACK:
                            touches_b = True
                        elif v == WHITE:
                            touches_w = True
                        elif not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((nx, ny))
                if touches_b and not touches_w:
                    black += len(region)
                elif touches_w and not touches_b:
                    white += len(region)
        return black, white + self.komi

    def __str__(self) -> str:
        chars = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        header = "   " + "".join(COLS[i] for i in range(self.size))
        lines = [header]
        for y in range(self.size):
            lines.append(f"{self.size - y:2d} " + "".join(chars[int(v)] for v in self.grid[y]))
        return "\n".join(lines)
