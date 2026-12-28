"""Unified engine front-end: builtin heuristic engine with optional KataGo upgrade."""

from __future__ import annotations

from copy import copy

from .ai import MoveSuggestion, suggest_moves
from .board import Board
from .katago import KataGoEngine


class EngineSyncer:
    """Pick the configured engine, fall back to builtin when KataGo misbehaves."""

    def __init__(self, katago: KataGoEngine):
        self.katago = katago
        self.last_engine = "内置启发式"
        self.last_error: str | None = None

    def suggest(self, board: Board, color: int, use_katago: bool = False, top_k: int = 5,
                time_limit: float = 1.5, lookahead: bool = True) -> tuple[list[MoveSuggestion], str]:
        if use_katago:
            try:
                out = self.katago.suggest_moves(board, color, top_k, time_limit)
                if out:
                    self.last_engine = "KataGo " + self.katago.version[:24]
                    self.last_error = None
                    return out, self.last_engine
                self.last_error = "KataGo 无候选，回退内置引擎"
            except Exception as exc:
                self.last_error = f"KataGo 异常（{exc}），回退内置引擎"
        out = suggest_moves(board, color, top_k, lookahead=lookahead)
        self.last_engine = "内置启发式"
        return out, self.last_engine

    def filter_legal(self, board: Board, suggestions: list[MoveSuggestion]) -> tuple[list[MoveSuggestion], bool]:
        """Keep only legal moves; returns (filtered, switched) where switched=True if best changed."""
        if not suggestions:
            return suggestions, False
        legal = [m for m in suggestions if board.is_legal(m.x, m.y, m.color)]
        if not legal:
            return suggestions, False
        switched = legal[0] is not suggestions[0]
        if switched:
            # Copy so cached suggestion objects are not mutated on every replay.
            replacement = copy(legal[0])
            replacement.reason = (replacement.reason + " · 次优(原推荐不合法)").strip(" ·")
            legal[0] = replacement
        return legal, switched
