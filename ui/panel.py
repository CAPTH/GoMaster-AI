"""Compact floating control panel with candidate list and winrate chart."""

from __future__ import annotations

from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class WinrateChart(QWidget):
    """Minimal black-perspective winrate trend line."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(58)
        self._series: list[float] = []

    def set_series(self, series: list[float]):
        self._series = list(series)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.setBrush(QColor(18, 24, 33))
        p.setPen(QPen(QColor(50, 64, 84), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 5, 5)
        mid = h / 2
        p.setPen(QPen(QColor(70, 82, 100, 120), 1, Qt.DashLine))
        p.drawLine(0, int(mid), w, int(mid))
        if len(self._series) < 2:
            p.setPen(QColor(130, 145, 165))
            p.setFont(QFont("Microsoft YaHei", 9))
            p.drawText(10, int(h / 2) + 4, "胜率走势（黑方视角）")
            p.end()
            return
        n = len(self._series)
        pts = [
            QPointF(6 + i * (w - 12) / (n - 1), h - 6 - v * (h - 12))
            for i, v in enumerate(self._series)
        ]
        pen = QPen(QColor(251, 191, 36), 2)
        p.setPen(pen)
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        for pt in (pts[0], pts[-1]):
            p.setBrush(QColor(251, 191, 36))
            p.drawEllipse(pt, 2.5, 2.5)
        p.end()


class ControlPanel(QWidget):
    toggled_run = pyqtSignal(bool)
    select_roi = pyqtSignal()
    select_quad = pyqtSignal()
    select_window = pyqtSignal()
    open_demo = pyqtSignal()
    play_suggestion = pyqtSignal()
    export_sgf = pyqtSignal(str)
    candidate_selected = pyqtSignal(int)
    settings_changed = pyqtSignal(dict)

    def __init__(self):
        super().__init__(None)
        self.setWindowTitle("GoMaster AI · 围棋实时助手")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        self.setMinimumWidth(340)
        self.resize(350, 760)
        self.move(1500, 70)
        self.setStyleSheet(
            """
            QWidget { background: #161b24; color: #e8edf5; font-family: 'Microsoft YaHei'; font-size: 11px; }
            QLabel#title { font-size: 15px; font-weight: bold; color: #6ee7c8; }
            QPushButton { background: #263244; border: 1px solid #3a4b63; border-radius: 5px; padding: 6px; }
            QPushButton:hover { background: #32445e; }
            QPushButton#start { background: #1f8a70; border-color: #2bb896; font-weight: bold; }
            QGroupBox { border: 1px solid #334155; border-radius: 6px; margin-top: 8px; padding-top: 16px; }
            QGroupBox::title { color: #93c5fd; subcontrol-origin: margin; left: 10px; }
            QComboBox, QSlider, QListWidget { background: #1f2937; }
            QListWidget::item { padding: 3px 6px; border-radius: 3px; }
            QListWidget::item:selected { background: #2d4a63; color: #fbbf24; }
            """
        )
        self._running = False
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        title = QLabel("GoMaster AI · 围棋实时助手")
        title.setObjectName("title")
        root.addWidget(title)
        self.lbl_status = QLabel("状态：未启动")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        row = QHBoxLayout()
        self.btn_start = QPushButton("开始实时分析 (Alt+F2)")
        self.btn_start.setObjectName("start")
        self.btn_start.clicked.connect(self._toggle)
        row.addWidget(self.btn_start)
        btn_demo = QPushButton("演示棋盘")
        btn_demo.clicked.connect(self.open_demo.emit)
        row.addWidget(btn_demo)
        root.addLayout(row)

        calib = QGroupBox("棋盘标定")
        form = QFormLayout(calib)
        self.cb_size = QComboBox()
        self.cb_size.addItems(["自动识别", "19 路", "13 路", "9 路"])
        form.addRow("棋盘路数", self.cb_size)
        r2 = QHBoxLayout()
        b_roi = QPushButton("框选棋盘 (Alt+F3)")
        b_roi.clicked.connect(self.select_roi.emit)
        b_quad = QPushButton("四点透视标定")
        b_quad.clicked.connect(self.select_quad.emit)
        r2.addWidget(b_roi)
        r2.addWidget(b_quad)
        form.addRow("", r2)
        b_win = QPushButton("绑定对局窗口（遮挡仍可识别）")
        b_win.clicked.connect(self.select_window.emit)
        form.addRow("", b_win)
        self.lbl_roi = QLabel("ROI：未设置（自动全屏）")
        form.addRow("", self.lbl_roi)
        root.addWidget(calib)

        opts = QGroupBox("分析设置")
        of = QFormLayout(opts)
        self.cb_capture = QComboBox()
        self.cb_capture.addItems(["窗口优先（推荐）", "仅桌面截屏"])
        of.addRow("捕获方式", self.cb_capture)
        self.cb_side = QComboBox()
        self.cb_side.addItems(["自动判断", "执黑", "执白"])
        of.addRow("轮到", self.cb_side)
        self.cb_depth = QComboBox()
        self.cb_depth.addItems(["精细（含应手预判）", "快速"])
        of.addRow("分析强度", self.cb_depth)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(8, 40)
        self.slider.setValue(14)
        self.lbl_interval = QLabel("1.4 s")
        ir = QHBoxLayout()
        ir.addWidget(self.slider)
        ir.addWidget(self.lbl_interval)
        of.addRow("刷新间隔", ir)
        self.chk_debug = QCheckBox("显示识别交点（调试）")
        of.addRow("", self.chk_debug)
        root.addWidget(opts)

        box = QGroupBox("实时识别与分析")
        vf = QVBoxLayout(box)
        self.lbl_board = QLabel("黑 0 · 白 0 · 识别置信度 --")
        vf.addWidget(self.lbl_board)
        self.lbl_best = QLabel("推荐：--")
        self.lbl_best.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        self.lbl_best.setStyleSheet("color: #fbbf24;")
        self.lbl_best.setWordWrap(True)
        vf.addWidget(self.lbl_best)
        self.list_cands = QListWidget()
        self.list_cands.setMaximumHeight(92)
        self.list_cands.itemClicked.connect(lambda item: self.candidate_selected.emit(self.list_cands.row(item)))
        vf.addWidget(self.list_cands)
        self.chart = WinrateChart()
        vf.addWidget(self.chart)
        self.lbl_perf = QLabel("耗时：--")
        vf.addWidget(self.lbl_perf)
        root.addWidget(box)

        row3 = QHBoxLayout()
        self.btn_play = QPushButton("点击建议落点")
        self.btn_play.clicked.connect(self.play_suggestion.emit)
        row3.addWidget(self.btn_play)
        b_sgf = QPushButton("导出 SGF")
        b_sgf.clicked.connect(self._export_sgf)
        row3.addWidget(b_sgf)
        root.addLayout(row3)
        self.chk_autoplay = QCheckBox("自动在屏幕上点击推荐点（谨慎开启）")
        root.addWidget(self.chk_autoplay)

        self.lbl_hint = QLabel("提示：先「绑定窗口」或「框选棋盘」，再开始分析；仅用于本地学习，请遵守平台规则。")
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet("color: #94a3b8;")
        root.addWidget(self.lbl_hint)

        for w in (self.cb_size, self.cb_side, self.cb_depth, self.cb_capture, self.chk_debug, self.chk_autoplay):
            w.currentIndexChanged.connect(self._emit_settings) if hasattr(w, "currentIndexChanged") else w.stateChanged.connect(self._emit_settings)
        self.slider.valueChanged.connect(self._on_slider)

    def _export_sgf(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出棋谱", "game.sgf", "SGF (*.sgf)")
        if path:
            self.export_sgf.emit(path)

    def _on_slider(self, v: int):
        self.lbl_interval.setText(f"{v / 10:.1f} s")
        self._emit_settings()

    def _emit_settings(self):
        self.settings_changed.emit(self.settings())

    def settings(self) -> dict:
        idx = self.cb_size.currentIndex()
        return {
            "size": [0, 19, 13, 9][idx],  # 0 = auto
            "side": ["auto", "black", "white"][self.cb_side.currentIndex()],
            "engine": "katago",
            "lookahead": self.cb_depth.currentIndex() == 0,
            "interval": self.slider.value() / 10.0,
            "debug": self.chk_debug.isChecked(),
            "autoplay": self.chk_autoplay.isChecked(),
            "capture_mode": "window" if self.cb_capture.currentIndex() == 0 else "screen",
        }

    def apply_settings(self, s: dict):
        size = s.get("size", 0)
        self.cb_size.setCurrentIndex([0, 19, 13, 9].index(size) if size in (0, 19, 13, 9) else 0)
        self.cb_side.setCurrentIndex(["auto", "black", "white"].index(s.get("side", "auto")))
        # Engine is fixed to KataGo; the saved value is kept for config compatibility.
        self.cb_depth.setCurrentIndex(0 if s.get("lookahead", True) else 1)
        self.slider.setValue(int(round(float(s.get("interval", 1.4)) * 10)))
        self.chk_debug.setChecked(bool(s.get("debug", False)))
        self.chk_autoplay.setChecked(False)
        self.cb_capture.setCurrentIndex(0 if s.get("capture_mode", "window") == "window" else 1)
        self.lbl_interval.setText(f"{self.slider.value() / 10:.1f} s")

    def set_roi_text(self, text: str):
        self.lbl_roi.setText(text)

    def set_status(self, text: str):
        self.lbl_status.setText(f"状态：{text}")

    def set_running(self, running: bool):
        self._running = running
        self.btn_start.setText("暂停分析 (Alt+F2)" if running else "开始实时分析 (Alt+F2)")

    def _toggle(self):
        self.set_running(not self._running)
        self.toggled_run.emit(self._running)

    def show_analysis(self, black: int, white: int, conf: float, suggestions: list, elapsed_ms: float,
                      engine_name: str, extra: str = "", winrates: list[float] | None = None):
        self.lbl_board.setText(f"黑 {black} · 白 {white} · 识别置信度 {conf:.0%}")
        self.list_cands.blockSignals(True)
        self.list_cands.clear()
        if suggestions:
            b = suggestions[0]
            stone = "黑" if b.color == 1 else "白"
            wr = f"{b.winrate:.0%}"
            self.lbl_best.setText(f"推荐 {stone} {b.sgf} · {b.reason}（胜率≈{wr}）")
            for i, m in enumerate(suggestions):
                lead = m.details.get("scoreLead")
                tail = f" · 目差 {lead:+.1f}" if lead is not None else ""
                self.list_cands.addItem(f"{i + 1}. {m.sgf}  {m.reason}  {m.winrate:.0%}{tail}")
            self.list_cands.setCurrentRow(0)
        else:
            self.lbl_best.setText("推荐：--")
        self.list_cands.blockSignals(False)
        self.chart.set_series(winrates or [])
        self.lbl_perf.setText(f"引擎：{engine_name} · 耗时 {elapsed_ms:.0f} ms {extra}")
