"""Multi-source turn (side-to-move) inference from board diffs and markers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.board import BLACK, EMPTY, WHITE


@dataclass
class TurnHint:
    color: int
    confidence: float
    source: str


def _from_diff(prev_grid: np.ndarray | None, grid: np.ndarray) -> TurnHint | None:
    if prev_grid is None or prev_grid.shape != grid.shape:
        return None
    added_b = int(np.count_nonzero((prev_grid == EMPTY) & (grid == BLACK)))
    added_w = int(np.count_nonzero((prev_grid == EMPTY) & (grid == WHITE)))
    if added_b > 0 and added_w == 0:
        return TurnHint(WHITE, 0.8, "落子差分")
    if added_w > 0 and added_b == 0:
        return TurnHint(BLACK, 0.8, "落子差分")
    return None


def _from_marker(last_move: tuple[int, int] | None, grid: np.ndarray) -> TurnHint | None:
    if last_move is None:
        return None
    x, y = last_move
    color = int(grid[y, x])
    if color in (BLACK, WHITE):
        return TurnHint(WHITE if color == BLACK else BLACK, 0.7, "最后一手标记")
    return None


def _from_counts(grid: np.ndarray, komi_handicap: bool = False) -> TurnHint | None:
    b = int(np.count_nonzero(grid == BLACK))
    w = int(np.count_nonzero(grid == WHITE))
    if b == w:
        return TurnHint(BLACK, 0.3, "子数")
    return TurnHint(WHITE if b > w else BLACK, 0.3, "子数")


def infer_turn(prev_grid: np.ndarray | None, grid: np.ndarray,
               last_move: tuple[int, int] | None = None) -> TurnHint:
    """Combine diff / marker / stone-count signals into one side-to-move estimate."""
    hints = [h for h in (_from_diff(prev_grid, grid), _from_marker(last_move, grid)) if h]
    hints.append(_from_counts(grid))
    best = max(hints, key=lambda h: h.confidence)
    return best
