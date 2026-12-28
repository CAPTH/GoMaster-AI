"""Always-on-top, click-through suggestion overlay drawn on the Go board."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPen,
)
from PyQt5.QtWidgets import QWidget


class SuggestionOverlay(QWidget):
    def __init__(self):
        super().__init__(None)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setGeometry(0, 0, 100, 100)

        self._point: tuple[float, float] | None = None
        self._label = ""
        self._sub = ""
        self._color = 1
        self._debug_points: np.ndarray | None = None
        # Fully static marker: no pulsing timer, so screen captures and the
        # frame-diff change detector see a stable overlay.

    def _physical_to_logical(self, x: float, y: float) -> tuple[float, float]:
        """Intersections are physical mss pixels; Qt widgets paint in logical coords."""
        scr = self.screen()
        dpr = scr.devicePixelRatio() or 1.0
        origin = scr.geometry().topLeft()
        return x / dpr - origin.x(), y / dpr - origin.y()

    def show_suggestion(self, screen_x: float, screen_y: float, label: str, sub: str, stone_color: int):
        scr = self.screen().geometry()
        self.setGeometry(scr)
        self._point = self._physical_to_logical(screen_x, screen_y)
        self._label = label
        self._sub = sub
        self._color = stone_color
        self.show()
        self.raise_()
        self.update()

    def set_debug_points(self, points: np.ndarray | None, grid_size: int = 19):
        self._grid_size = grid_size
        if points is not None:
            scr = self.screen()
            dpr = scr.devicePixelRatio() or 1.0
            origin = scr.geometry().topLeft()
            arr = np.asarray(points, dtype=np.float32).copy()
            arr[:, 0] = arr[:, 0] / dpr - origin.x()
            arr[:, 1] = arr[:, 1] / dpr - origin.y()
            self._debug_points = arr
            if not self.isVisible():
                self.setGeometry(scr.geometry())
        else:
            self._debug_points = None
        self.update()

    def clear(self):
        self._point = None
        self.update()

    def paintEvent(self, _event):
        if self._debug_points is not None:
            p = QPainter(self)
            p.setPen(QPen(QColor(0, 230, 180, 140), 1))
            for x, y in self._debug_points:
                ix, iy = int(x), int(y)
                if 0 <= ix < self.width() and 0 <= iy < self.height():
                    p.drawEllipse(ix - 2, iy - 2, 4, 4)
            p.end()
        if self._point is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        x, y = self._point
        ring_r = 16
        alpha = 210

        accent = QColor(255, 82, 82, alpha) if self._color == 1 else QColor(40, 130, 255, alpha)
        # Keep the intersection center clear: no filled ghost stone or center cross,
        # so the suggestion marker cannot alter stone classification on desktop captures.
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(accent, 3))
        p.drawEllipse(int(x - ring_r), int(y - ring_r), int(2 * ring_r), int(2 * ring_r))
        p.setPen(QPen(QColor(255, 255, 255, 220), 1))
        p.drawLine(int(x - ring_r - 8), int(y), int(x - ring_r - 2), int(y))
        p.drawLine(int(x + ring_r + 2), int(y), int(x + ring_r + 8), int(y))
        p.drawLine(int(x), int(y - ring_r - 8), int(x), int(y - ring_r - 2))
        p.drawLine(int(x), int(y + ring_r + 2), int(x), int(y + ring_r + 8))

        # Callout box pinned to the top edge, away from the board area
        font = QFont("Microsoft YaHei", 11, QFont.Bold)
        p.setFont(font)
        tm = p.fontMetrics()
        w = max(tm.width(self._label), tm.width(self._sub)) + 26
        h = 52
        bw, bh = self.width(), self.height()
        bx = min(max(12, int(bw / 2 - w / 2)), bw - w - 12)
        by = 10

        p.setBrush(QColor(22, 26, 34, 224))
        p.setPen(QPen(accent, 2))
        p.drawRoundedRect(bx, by, w, h, 9, 9)
        p.setPen(QColor(255, 255, 255, 245))
        p.drawText(bx + 13, by + 21, self._label)
        p.setFont(QFont("Microsoft YaHei", 9))
        p.setPen(QColor(190, 205, 225, 235))
        p.drawText(bx + 13, by + 41, self._sub)
        p.end()
