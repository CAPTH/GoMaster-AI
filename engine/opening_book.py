"""Professional game book: retrieve the best move from a corpus of real pro games.

`book/pro_games.db` holds every position from tens of thousands of professional
SGFs, with packed continuation statistics (move, games, black wins). The best
move is chosen by Bayesian-smoothed winrate from the mover's perspective plus a
small sample-size preference — i.e. the move proven best by professional play,
not by a heuristic or shallow AI search. When a position is absent from the
corpus ("out of book"), the controller falls back to the AI engine.
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
import threading
from pathlib import Path

import numpy as np

from .ai import MoveSuggestion
from .board import BLACK, WHITE, Board, coord_to_sgf

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "book" / "pro_games.db"
PACK = struct.Struct("<BBHH")
PRIOR = 6.0  # pseudo-games for winrate smoothing toward 0.5


def position_key(grid: np.ndarray, color: int) -> bytes:
    return hashlib.blake2b(bytes((color,)) + grid.tobytes(), digest_size=8).digest()


class OpeningBook:
    """Full-game professional corpus lookup (SQLite, read-only)."""

    def __init__(self, load_index: bool = True):
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self.games = 0
        self.position_count = 0
        self.files: list[str] = []
        self._cache: dict[bytes, bytes | None] = {}
        if load_index and DB.exists():
            try:
                con = self._connection()
                try:
                    meta = dict(con.execute("SELECT k, v FROM meta"))
                    self.position_count = int(meta.get("positions", 0))
                    self.games = int(meta.get("games", 0))
                except sqlite3.OperationalError:
                    self.position_count = con.execute("SELECT COUNT(*) FROM pos").fetchone()[0]
                    self.games = 292621
                self.files.append(DB.name)
            except sqlite3.DatabaseError:
                # Corrupted/unreadable DB must not prevent the assistant from starting;
                # the builtin heuristic engine takes over.
                self.close()

    def _connection(self) -> sqlite3.Connection | None:
        """SQLite connections are thread-affine: give each thread its own read-only handle."""
        if not DB.exists():
            return None
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
            self._local.con = con
            self._connections.append(con)
        return con

    def close(self):
        for con in self._connections:
            try:
                con.close()
            except sqlite3.Error:
                pass
        self._connections.clear()
        self._local = threading.local()

    def lookup(self, board: Board, color: int) -> list[tuple[int, int, int, int]]:
        """Return candidate (x, y, games, black_wins) from pro games for this position."""
        key = position_key(board.grid, color)
        if key in self._cache:
            blob = self._cache[key]
        else:
            con = self._connection()
            if con is None:
                return []
            try:
                row = con.execute("SELECT c FROM pos WHERE k=?", (key,)).fetchone()
            except sqlite3.DatabaseError:
                return []
            blob = row[0] if row else None
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[key] = blob
        if not blob:
            return []
        return [(x, y, count, bw2 / 2.0)
                for x, y, count, bw2 in (PACK.unpack_from(blob, off)
                                         for off in range(0, len(blob), PACK.size))]

    def best_move(self, board: Board, color: int, min_games: int = 1) -> MoveSuggestion | None:
        """Pick the move with the best pro-game winrate (smoothed) and support."""
        cands = [c for c in self.lookup(board, color) if c[2] >= min_games]
        if not cands:
            return None
        best = None
        for x, y, count, black_wins in cands:
            if not (0 <= x < board.size and 0 <= y < board.size) or not board.is_legal(x, y, color):
                continue
            wins = black_wins if color == BLACK else count - black_wins
            wr = (wins + PRIOR * 0.5) / (count + PRIOR)
            rank = wr + 0.06 * math.log1p(count)  # small preference for well-supported lines
            if best is None or rank > best[0]:
                best = (rank, x, y, count, wr)
        if best is None:
            return None
        _, x, y, count, wr = best
        cnt_text = f"{count}+" if count >= 65535 else str(count)
        return MoveSuggestion(
            x=x, y=y, color=color, sgf=coord_to_sgf(x, y, board.size),
            score=round(wr, 4), winrate=round(wr, 3), confidence=min(1.0, count / 50.0),
            reason=f"职业棋谱最优({cnt_text}局/胜率{wr:.0%})",
            details={"engine": "ProGameBook", "games": count, "winrate": round(wr, 3)},
        )

    def suggest(self, board: Board, color: int) -> MoveSuggestion | None:
        """Controller interface: only well-supported pro consensus (>=3 games),
        otherwise None so the AI engine takes over."""
        return self.best_move(board, color, min_games=3)
