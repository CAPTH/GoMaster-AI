"""Full-screen ROI / corner calibration widget and built-in demo board."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget


class RegionSelector(QWidget):
    rect_selected = pyqtSignal(tuple)  # (left, top, width, height) absolute screen coords
    quad_selected = pyqtSignal(list)  # 4 (x, y) absolute screen coords: TL, TR, BR, BL
    point_clicked = pyqtSignal(int, int)  # absolute screen coords for window picking
    cancelled = pyqtSignal()

    def __init__(self, mode: str = "rect"):
        super().__init__(None)
        self.mode = mode
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        scr = self.screen().geometry()
        self.setGeometry(scr)
        self._origin = scr.topLeft()
        self._start = None
        self._end = None
        self._points: list[tuple[int, int]] = []
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.show()
        self.raise_()

    def mousePressEvent(self, e):
        pos = (e.pos().x(), e.pos().y())
        if e.button() == Qt.RightButton:
            self.close()
            self.cancelled.emit()
            return
        if self.mode == "window":
            abs_x, abs_y = pos[0] + self._origin.x(), pos[1] + self._origin.y()
            self.close()
            self.point_clicked.emit(abs_x, abs_y)
        elif self.mode == "rect":
            self._start = pos
            self._end = pos
        else:
            if len(self._points) < 4:
                self._points.append(pos)
                if len(self._points) == 4:
                    abs_quad = [(x + self._origin.x(), y + self._origin.y()) for x, y in self._points]
                    self.close()
                    self.quad_selected.emit(abs_quad)
            self.update()

    def mouseMoveEvent(self, e):
        if self._start is not None:
            self._end = (e.pos().x(), e.pos().y())
            self.update()

    def mouseReleaseEvent(self, e):
        if self.mode == "rect" and self._start is not None and e.button() == Qt.LeftButton:
            self._end = (e.pos().x(), e.pos().y())
            x1, y1 = self._start
            x2, y2 = self._end
            left, top = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            self.close()
            if w >= 80 and h >= 80:
                self.rect_selected.emit((left + self._origin.x(), top + self._origin.y(), w, h))
            else:
                self.cancelled.emit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close()
            self.cancelled.emit()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 70))
        pen = QPen(QColor(0, 230, 180), 2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(QColor(0, 230, 180, 30))
        if self.mode == "rect" and self._start is not None and self._end is not None:
            x1, y1 = self._start
            x2, y2 = self._end
            p.drawRect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
        else:
            pts = self._points
            if len(pts) >= 2:
                for a, b in zip(pts, pts[1:]):
                    p.drawLine(a[0], a[1], b[0], b[1])
            if len(pts) == 4:
                p.drawLine(pts[3][0], pts[3][1], pts[0][0], pts[0][1])
            for i, (x, y) in enumerate(pts):
                p.setBrush(QColor(255, 190, 40))
                p.drawEllipse(x - 6, y - 6, 12, 12)
                p.setPen(QColor(255, 255, 255))
                p.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
                p.drawText(x + 10, y - 8, ["左上", "右上", "右下", "左下"][i])
                p.setPen(pen)
        p.setPen(QColor(255, 255, 255))
        p.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        if self.mode == "window":
            text = "点击对局窗口任意位置以绑定该窗口（被遮挡时仍可识别），右键/Esc 取消"
        elif self.mode == "rect":
            text = "拖动鼠标框选棋盘网格外框（从左上角交叉点到右下角交叉点），Esc 取消"
        else:
            text = "依次点击四个角点交叉位置：左上 → 右上 → 右下 → 左下，右键/Esc 取消"
        p.drawText(40, 48, text)
        p.end()


class DemoBoardWindow(QWidget):
    """Displays a synthetic Go board so the whole capture -> recognition -> suggestion loop can be tested."""

    def __init__(self, grid: np.ndarray):
        super().__init__(None)
        self.setWindowTitle("GoMaster AI · 演示棋盘（可点击落子）")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        self.resize(820, 880)
        self.move(120, 70)
        self.grid = grid.copy()
        self._label = QLabel()
        self._label.setAlignment(Qt.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._label)
        tip = QLabel("点击棋盘落子（黑先交替）· 本窗口用于测试实时屏幕识别与建议")
        tip.setAlignment(Qt.AlignCenter)
        layout.addWidget(tip)
        self._render()

    def _render(self):
        from vision.synthetic import render_board_image

        img = render_board_image(self.grid, spacing=38, margin=52)
        rgb = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_BGR888)
        self._label.setPixmap(QPixmap.fromImage(qimg.copy()).scaled(780, 780, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._geometry = (w, h)

    def set_grid(self, grid: np.ndarray):
        self.grid = grid.copy()
        self._render()

    def play_at(self, x: int, y: int, color: int) -> bool:
        if 0 <= x < self.grid.shape[0] and 0 <= y < self.grid.shape[0] and self.grid[y, x] == 0:
            self.grid[y, x] = color
            self._render()
            return True
        return False

    def mousePressEvent(self, e):
        # Map click from displayed pixmap back to board grid indices
        pix = self._label.pixmap()
        if pix is None:
            return
        scaled = pix.size()
        label_rect = self._label.geometry()
        # Pixmap is centered inside label
        ox = label_rect.x() + (label_rect.width() - scaled.width()) // 2
        oy = label_rect.y() + (label_rect.height() - scaled.height()) // 2
        px = (e.pos().x() - ox) * self._geometry[0] / scaled.width()
        py = (e.pos().y() - oy) * self._geometry[1] / scaled.height()
        n = self.grid.shape[0]
        spacing, margin = 38, 52
        x = int(round((px - margin) / spacing))
        y = int(round((py - margin) / spacing))
        if 0 <= x < n and 0 <= y < n:
            cnt_b = int(np.count_nonzero(self.grid == 1))
            cnt_w = int(np.count_nonzero(self.grid == 2))
            color = 1 if cnt_b == cnt_w else 2
            if self.play_at(x, y, color):
                self.update()
