"""Move history inferred from detected boards, with SGF export and winrate series."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .board import BLACK, EMPTY, WHITE, Board, coord_to_sgf, coord_to_sgf_ff


@dataclass
class MoveRecord:
    color: int
    x: int
    y: int
    sgf: str
    winrate_black: float | None = None
    reason: str = ""


class GameHistory:
    def __init__(self, size: int = 19, komi: float = 6.5):
        self.size = size
        self.komi = komi
        self.moves: list[MoveRecord] = []
        self.last_grid: np.ndarray | None = None
        self.start_grid: np.ndarray | None = None
        self._pending_winrate: float | None = None
        self._pending_reason = ""

    def reset(self, size: int | None = None, komi: float | None = None):
        if size is not None:
            self.size = size
        if komi is not None:
            self.komi = komi
        self.moves.clear()
        self.last_grid = None
        self.start_grid = None
        self._pending_winrate = None
        self._pending_reason = ""

    def note_suggestion(self, winrate: float | None, color: int, reason: str = ""):
        """Remember the top suggestion so its winrate/reason can tag the actual move."""
        if winrate is None:
            self._pending_winrate = None
        else:
            self._pending_winrate = winrate if color == BLACK else 1.0 - winrate
        self._pending_reason = reason

    def update(self, board: Board, suggestions: list | None = None, to_move: int = BLACK) -> bool:
        """Infer newly played move(s) from board diff. Returns True if a move was recorded."""
        if self.start_grid is None:
            self.start_grid = board.grid.copy()
        if self.last_grid is None:
            self.last_grid = board.grid.copy()
            return False
        old, new = self.last_grid, board.grid
        if old.shape != new.shape:
            # Board size changed (e.g. auto-detection switched 19 -> 9): treat as reset
            self.reset(board.size, board.komi)
            self.start_grid = new.copy()
            self.last_grid = new.copy()
            return False
        diff = old != new
        changed = int(np.count_nonzero(diff))
        if changed == 0:
            return False
        # Board reset / external change: start a fresh game record
        removed = int(np.count_nonzero((old != EMPTY) & (new == EMPTY)))
        if changed > 8 or removed > 4:
            self.reset(board.size, board.komi)
            self.start_grid = board.grid.copy()
            self.last_grid = board.grid.copy()
            return False

        ys, xs = np.nonzero(diff)
        placed = [(int(x), int(y), int(new[y, x])) for y, x in zip(ys, xs) if new[y, x] != EMPTY]
        if not placed:
            self.last_grid = new.copy()
            return False

        # Prefer a placed stone matching the previous suggestion or the expected turn
        best = None
        expected = WHITE if (self.moves and self.moves[-1].color == BLACK) else BLACK
        if to_move in (BLACK, WHITE):
            expected = to_move
        for x, y, color in placed:
            sgf = coord_to_sgf(x, y, board.size)
            if suggestions and any(m.sgf == sgf for m in suggestions[:3]):
                best = (x, y, color)
                break
            if color == expected and best is None:
                best = (x, y, color)
        if best is None:
            best = placed[0]
        x, y, color = best
        self.moves.append(
            MoveRecord(color, x, y, coord_to_sgf(x, y, board.size), self._pending_winrate, self._pending_reason)
        )
        self._pending_winrate = None
        self._pending_reason = ""
        self.last_grid = new.copy()
        return True

    def winrate_series(self) -> list[float]:
        return [m.winrate_black for m in self.moves if m.winrate_black is not None]

    def to_sgf(self, result: str = "") -> str:
        esc = lambda s: s.replace("\\", "\\\\").replace("]", "\\]")
        lines = [
            "(;GM[1]FF[4]CA[UTF-8]AP[GoMaster-AI]",
            f"SZ[{self.size}]KM[{self.komi}]RU[Chinese]",
            f"PB[Black]PW[White]",
        ]
        if result:
            lines.append(f"RE[{esc(result)}]")
        if self.start_grid is not None and np.any(self.start_grid != EMPTY):
            for color, tag in ((BLACK, "AB"), (WHITE, "AW")):
                coords = [
                    coord_to_sgf_ff(x, y, self.size)
                    for y in range(self.size)
                    for x in range(self.size)
                    if int(self.start_grid[y, x]) == color
                ]
                if coords:
                    lines.append(f"{tag}[{']'.join(coords)}]")
        for m in self.moves:
            tag = "B" if m.color == BLACK else "W"
            comment = ""
            if m.reason:
                comment += m.reason
            if m.winrate_black is not None:
                comment += (", " if comment else "") + f"黑胜率≈{m.winrate_black:.0%}"
            lines.append(f";{tag}[{coord_to_sgf_ff(m.x, m.y, self.size)}]" + (f"C[{esc(comment)}]" if comment else ""))
        return "\n".join(lines) + ")\n"

    def save(self, path: str | Path, result: str = "") -> bool:
        try:
            Path(path).write_text(self.to_sgf(result), encoding="utf-8")
            return True
        except Exception:
            return False
