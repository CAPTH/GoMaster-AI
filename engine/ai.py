"""Offline Go move suggestion engine: tactical reading + influence evaluation.

Runs without any external model. Optionally upgrade to KataGo via engine.katago.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .board import BLACK, EMPTY, WHITE, Board, coord_to_sgf, opponent


@dataclass
class MoveSuggestion:
    x: int
    y: int
    color: int
    sgf: str
    score: float
    winrate: float
    confidence: float
    reason: str
    details: dict = field(default_factory=dict)


def _influence_kernel(radius: int = 4, sigma: float = 1.7) -> np.ndarray:
    r = radius
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    d2 = xx * xx + yy * yy
    k = np.exp(-d2 / (2 * sigma * sigma))
    k[(np.abs(xx) + np.abs(yy)) > 6] = 0.0
    return k


KERNEL = _influence_kernel()


def influence_map(board: Board) -> np.ndarray:
    """Signed influence field: positive = black, negative = white."""
    n = board.size
    sign = np.where(board.grid == BLACK, 1.0, np.where(board.grid == WHITE, -1.0, 0.0))
    r = KERNEL.shape[0] // 2
    out = np.zeros((n, n), dtype=np.float32)
    for dy in range(-r, r + 1):
        y0, y1 = max(0, dy), min(n, n + dy)
        sy0, sy1 = y0 - dy, y1 - dy
        for dx in range(-r, r + 1):
            w = float(KERNEL[dy + r, dx + r])
            if w < 0.01:
                continue
            x0, x1 = max(0, dx), min(n, n + dx)
            sx0, sx1 = x0 - dx, x1 - dx
            out[y0:y1, x0:x1] += sign[sy0:sy1, sx0:sx1] * w
    return out


def add_stone_influence(inf: np.ndarray, x: int, y: int, color: int) -> np.ndarray:
    n = inf.shape[0]
    r = KERNEL.shape[0] // 2
    sign = 1.0 if color == BLACK else -1.0
    out = inf.copy()
    for dy in range(-r, r + 1):
        py = y + dy
        if not 0 <= py < n:
            continue
        ky = dy + r
        for dx in range(-r, r + 1):
            px = x + dx
            if not 0 <= px < n:
                continue
            w = float(KERNEL[ky, dx + r])
            if w >= 0.01:
                out[py, px] += sign * w
    return out


def _position_weights(size: int, phase: float) -> np.ndarray:
    """phase: 0 = opening, 1 = mid/endgame."""
    yy, xx = np.mgrid[0:size, 0:size]
    edge = np.minimum(np.minimum(xx, size - 1 - xx), np.minimum(yy, size - 1 - yy))
    opening = np.where(edge == 2, 1.35, np.where(edge == 3, 1.2, np.where(edge == 1, 0.75, 0.55)))
    mid = np.where(edge <= 3, 1.05, 0.95) + 0.08 * (1 - np.abs(edge - 3) / max(1, size / 2))
    return (1 - phase) * opening + phase * mid


def static_eval(board: Board, inf: np.ndarray | None = None) -> float:
    """Positive means BLACK is ahead, in heuristic points."""
    if inf is None:
        inf = influence_map(board)
    stones = int(np.count_nonzero(board.grid == BLACK)) + int(np.count_nonzero(board.grid == WHITE))
    phase = min(1.0, stones / (board.size * board.size * 0.35))
    weights = _position_weights(board.size, phase)
    territory = np.clip(inf, -1.2, 1.2) * (board.grid == EMPTY)
    return float(np.sum(inf * weights * 0.55) + np.sum(territory) * 1.6)


def _star_points(size: int) -> list[tuple[int, int]]:
    if size == 19:
        pts = [(3, 3), (15, 3), (3, 15), (15, 15), (9, 9), (9, 3), (3, 9), (15, 9), (9, 15)]
    elif size == 13:
        pts = [(3, 3), (9, 3), (3, 9), (9, 9), (6, 6), (6, 3), (3, 6), (9, 6), (6, 9)]
    else:
        pts = [(2, 2), (6, 2), (2, 6), (6, 6), (4, 4)]
    return pts


def _is_eye_like(board: Board, x: int, y: int, color: int) -> bool:
    nbs = board.neighbors(x, y)
    return len(nbs) >= 3 and all(board.grid[ny, nx] == color for nx, ny in nbs)


def _tactical_features(board: Board, x: int, y: int, color: int, captures: int) -> dict:
    """Evaluate the move assuming it has just been played at (x, y)."""
    enemy = opponent(color)
    own_stones, own_libs = board.group_and_liberties(x, y)
    own_lib_count = len(own_libs)

    enemy_groups: dict[frozenset, int] = {}
    friendly_neighbors = 0
    adjacent_enemy = 0
    for nx, ny in board.neighbors(x, y):
        v = int(board.grid[ny, nx])
        if v == color:
            friendly_neighbors += 1
        elif v == enemy:
            adjacent_enemy += 1
            stones, libs = board.group_and_liberties(nx, ny)
            enemy_groups[frozenset(stones)] = len(libs)

    atari_groups = [len(g) for g, libs in enemy_groups.items() if libs == 1]
    low_lib_enemy = sum(1 for libs in enemy_groups.values() if libs <= 2)

    score = 0.0
    reasons: list[str] = []

    # Capturing and atari
    score += captures * (18.0 + 2.5 * max(0, captures - 1))
    if captures:
        reasons.append("提子")
    for size_g in atari_groups:
        score += 10.0 + 3.0 * size_g
        reasons.append("打吃")
    score += low_lib_enemy * 1.2

    # Rescuing / connecting own groups
    if friendly_neighbors:
        score += 0.6 * friendly_neighbors
        if own_lib_count <= 2 and captures == 0:
            score += 6.5 + 2.2 * len(own_stones)
            reasons.append("连接/做活")
        elif friendly_neighbors >= 2 and own_lib_count >= 4:
            score += 0.8
            reasons.append("连接")

    # Cutting enemy groups
    if len(enemy_groups) >= 2:
        score += 2.2 * (len(enemy_groups) - 1)
        reasons.append("分断")

    # Self atari / heavy penalty for filling own eye
    if own_lib_count == 1:
        pen = 13.0 + 2.5 * len(own_stones) - min(6.0, captures * 2.0)
        score -= pen
        reasons.append("注意打吃")
    if _is_eye_like(board, x, y, color) and captures == 0 and own_lib_count <= 2:
        score -= 18.0
        reasons = ["避免填眼"]

    # Shape: avoid dense clumping
    own_around = sum(
        1
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dx or dy)
        and board.in_bounds(x + dx, y + dy)
        and board.grid[y + dy, x + dx] == color
    )
    if own_around >= 3:
        score -= 1.8 * (own_around - 2)

    return {"tactical": score, "reasons": reasons, "atari_enemy": len(atari_groups),
            "own_libs": own_lib_count, "captures": captures, "own_group": len(own_stones),
            "adjacent_enemy": adjacent_enemy}


def _candidate_points(board: Board, color: int, base_inf: np.ndarray) -> list[tuple[int, int]]:
    n = board.size
    stones = int(np.count_nonzero(board.grid != EMPTY))
    near = np.zeros((n, n), dtype=bool)
    sy, sx = np.nonzero(board.grid != EMPTY)
    for px, py in zip(sx.tolist(), sy.tolist()):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = px + dx, py + dy
                if 0 <= nx < n and 0 <= ny < n:
                    near[ny, nx] = True
    if stones == 0 or stones <= 6:
        for px, py in _star_points(n):
            near[py, px] = True
            for nx, ny in board.neighbors(px, py):
                near[ny, nx] = True
    points = []
    for y in range(n):
        for x in range(n):
            if board.grid[y, x] == EMPTY and near[y, x] and board.is_legal(x, y, color):
                points.append((x, y))
    return points


def _quick_score(board: Board, x: int, y: int, color: int, base_inf: np.ndarray,
                 weights: np.ndarray, opening: bool) -> tuple[float, dict]:
    clone = board.clone()
    captured, _ = clone._try_play(x, y, color)
    if captured is None:
        return -1e9, {}
    cap = len(captured)
    feat = _tactical_features(clone, x, y, color, cap)
    new_inf = add_stone_influence(base_inf, x, y, color)
    delta_inf = float(np.sum((new_inf - base_inf) * weights))
    empties = clone.grid == EMPTY
    delta_terr = float(np.sum(np.clip(new_inf, -1.2, 1.2) * empties) - np.sum(np.clip(base_inf, -1.2, 1.2) * (board.grid == EMPTY)))
    score = feat["tactical"] + 0.06 * delta_inf + 0.15 * delta_terr
    if opening:
        stars = _star_points(board.size)
        if (x, y) in stars:
            score += 3.5
        edge = min(x, board.size - 1 - x, y, board.size - 1 - y)
        if edge == 2 or edge == 3:
            score += 1.6
    return score, {"features": feat, "inf_delta": delta_inf, "terr_delta": delta_terr}


def suggest_moves(board: Board, color: int, top_k: int = 3, lookahead: bool = True) -> list[MoveSuggestion]:
    """Return ranked move suggestions for `color` on `board`."""
    t0 = time.perf_counter()
    base_inf = influence_map(board)
    stones = int(np.count_nonzero(board.grid != EMPTY))
    opening = stones <= max(6, board.size)
    phase = min(1.0, stones / (board.size * board.size * 0.35))
    weights = _position_weights(board.size, phase)
    enemy = opponent(color)

    candidates = _candidate_points(board, color, base_inf)
    if not candidates:
        return []

    scored = []
    for x, y in candidates:
        s, info = _quick_score(board, x, y, color, base_inf, weights, opening)
        scored.append((s, x, y, info))
    scored.sort(key=lambda t: t[0], reverse=True)

    shortlist = scored[: min(34, len(scored))]
    final = []
    for s, x, y, info in shortlist:
        penalty = 0.0
        if lookahead:
            after = board.clone()
            after.play(x, y, color)
            reply_inf = add_stone_influence(base_inf, x, y, color)
            reply_cands = _candidate_points(after, enemy, reply_inf)
            best_reply = -1e9
            for rx, ry in reply_cands:
                rs, rinfo = _quick_score(after, rx, ry, enemy, reply_inf, weights, False)
                if rs > best_reply:
                    best_reply = rs
            # Only subtract dangerous opponent continuations (captures, atari, big moves)
            penalty = max(0.0, best_reply - 6.0) * 0.45
        final.append((s - penalty, x, y, info))

    final.sort(key=lambda t: t[0], reverse=True)
    top = final[:top_k]

    best_score = top[0][0]
    exp_scores = [math.exp(max(-20.0, min(20.0, (t[0] - best_score) / 2.5))) for t in top]
    z = sum(exp_scores) or 1.0

    suggestions: list[MoveSuggestion] = []
    sign = 1.0 if color == BLACK else -1.0
    for (s, x, y, info), e in zip(top, exp_scores):
        feat = info["features"]
        reasons = feat["reasons"]
        if not reasons:
            if opening:
                reasons = ["布局要点"]
            elif feat["adjacent_enemy"]:
                reasons = ["接触战 / 侵消"]
            else:
                reasons = ["扩张势力"]
        reason = " / ".join(dict.fromkeys(reasons[:2]))
        after = board.clone()
        after.play(x, y, color)
        adv = sign * (static_eval(after) - board.komi) + 0.6 * (s - best_score)
        winrate = 1.0 / (1.0 + math.exp(-adv / 25.0))
        suggestions.append(
            MoveSuggestion(
                x=x,
                y=y,
                color=color,
                sgf=coord_to_sgf(x, y, board.size),
                score=round(s, 2),
                winrate=round(winrate, 3),
                confidence=round(e / z, 3),
                reason=reason,
                details={
                    "captures": feat["captures"],
                    "own_libs": feat["own_libs"],
                    "atari_enemy": feat["atari_enemy"],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "candidates": len(candidates),
                },
            )
        )
    return suggestions


def evaluate_position(board: Board, to_move: int) -> dict:
    """Heuristic position summary: score difference, estimated win rate for to_move."""
    inf = influence_map(board)
    b_adv = static_eval(board, inf)  # positive = black ahead
    black_area, white_area = board.area_score()
    adv = (b_adv - board.komi) if to_move == BLACK else -(b_adv - board.komi)
    return {
        "influence_black": round(b_adv, 1),
        "area_black": black_area,
        "area_white": round(white_area, 1),
        "winrate_to_move": round(1.0 / (1.0 + math.exp(-adv / 45.0)), 3),
    }
