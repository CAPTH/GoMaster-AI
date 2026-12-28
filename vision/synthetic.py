"""Synthetic Go board renderer for calibration tests and the built-in demo board."""

from __future__ import annotations

import cv2
import numpy as np


def render_board_image(
    grid: np.ndarray,
    spacing: int = 38,
    margin: int = 52,
    wood: tuple[int, int, int] = (222, 186, 128),
    angle: float = 0.0,
    last_move: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render an RGB image of a Go board from a (size, size) stone matrix."""
    n = int(grid.shape[0])
    side = (n - 1) * spacing + 2 * margin
    # subtle wood texture
    rng = np.random.default_rng(42)
    base = np.zeros((side, side, 3), dtype=np.float32)
    for c, val in enumerate(wood):
        base[:, :, c] = val
    noise = rng.normal(0, 2.2, (side, side)).astype(np.float32)
    grain = 3.0 * np.sin(np.linspace(0, 34 * np.pi, side))[:, None]
    base += (noise + grain)[:, :, None] * np.array([1.0, 0.9, 0.7])
    img = np.clip(base, 0, 255).astype(np.uint8)

    line_color = (52, 40, 28)
    for i in range(n):
        p = margin + i * spacing
        cv2.line(img, (margin, p), (margin + (n - 1) * spacing, p), line_color, 1, cv2.LINE_AA)
        cv2.line(img, (p, margin), (p, margin + (n - 1) * spacing), line_color, 1, cv2.LINE_AA)

    stars = [(3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)]
    if n % 2 == 1:
        stars.append((n // 2, n // 2))
    for x, y in stars:
        if 0 <= x < n and 0 <= y < n:
            cv2.circle(img, (margin + x * spacing, margin + y * spacing), 4, line_color, -1, cv2.LINE_AA)

    r = int(spacing * 0.46)
    for y in range(n):
        for x in range(n):
            v = int(grid[y, x])
            if v == 0:
                continue
            cx, cy = margin + x * spacing, margin + y * spacing
            if v == 1:
                cv2.circle(img, (cx, cy), r, (24, 24, 26), -1, cv2.LINE_AA)
                cv2.circle(img, (cx - r // 4, cy - r // 4), max(2, r // 3), (62, 62, 68), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), r + 1, (70, 62, 52), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), r, (244, 242, 236), -1, cv2.LINE_AA)
                cv2.circle(img, (cx - r // 4, cy - r // 4), max(2, r // 3), (255, 255, 252), -1, cv2.LINE_AA)

    if last_move is not None:
        lx, ly = last_move
        if 0 <= lx < n and 0 <= ly < n:
            cx, cy = margin + lx * spacing, margin + ly * spacing
            cv2.circle(img, (cx, cy), int(spacing * 0.30), (205, 55, 35), 3, cv2.LINE_AA)

    if abs(angle) > 0.01:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        border = tuple(int(v) for v in wood)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return img
