"""GoMaster AI - real-time screen Go board recognition & move suggestion."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QPoint, QTimer, Qt, pyqtSlot
from PyQt5.QtWidgets import QApplication, QMessageBox

from engine.board import BLACK, EMPTY, WHITE, Board
from engine.history import GameHistory
from engine.katago import KataGoEngine
from engine.opening_book import OpeningBook
from engine.syncer import EngineSyncer
from engine.worker import AnalysisWorker
from ui.calibrate import DemoBoardWindow, RegionSelector
from ui.overlay import SuggestionOverlay
from ui.panel import ControlPanel
from vision.capture import ScreenCapture
from vision.detector import BoardDetector
from vision.scaling import DisplayScaling
from vision.turn import infer_turn

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"


class GoMasterController(QObject):
    def __init__(self):
        super().__init__()
        self.config = self._load_config()
        self.capture = ScreenCapture()
        self.overlay = SuggestionOverlay()
        self.panel = ControlPanel()
        self.katago = KataGoEngine()
        self.syncer = EngineSyncer(self.katago)
        self.book = OpeningBook()
        self.scaling = DisplayScaling()
        self.history = GameHistory()
        self.panel.apply_settings(self.config)
        self.window_hwnd = None
        self.window_title = ""
        self.window_roi = tuple(self.config["window_roi"]) if self.config.get("window_roi") else None
        self.roi = tuple(self.config["roi"]) if self.config.get("roi") else None
        self.quad = None
        self.demo: DemoBoardWindow | None = None
        self.selector: RegionSelector | None = None
        self.current_suggestions: list = []
        self.current_detection = None
        self._overlay_point: tuple[float, float] | None = None
        self._locked_size: int | None = None
        self._size_votes = 0
        self.selected_candidate_idx = 0
        self.latest_frame = None
        self.latest_origin = (0, 0)
        self.force_refresh = True
        self._last_click_time = 0.0
        self._last_click_key = None
        self._pending_verify = None
        self._failed_points: dict[tuple, int] = {}
        self._last_grid_for_turn: np.ndarray | None = None
        self._last_stable_grid: np.ndarray | None = None
        self._unchanged_cycles = 0
        self.worker = AnalysisWorker(self)
        self.worker.result.connect(self.on_result)
        self.worker.request_capture.connect(self.capture_frame, Qt.BlockingQueuedConnection)

        self.panel.toggled_run.connect(self.set_running)
        self.panel.select_roi.connect(lambda: self.begin_calibration("rect"))
        self.panel.select_quad.connect(lambda: self.begin_calibration("quad"))
        self.panel.select_window.connect(lambda: self.begin_calibration("window"))
        self.panel.open_demo.connect(self.open_demo)
        self.panel.play_suggestion.connect(self.apply_suggestion)
        self.panel.export_sgf.connect(self.export_sgf)
        self.panel.candidate_selected.connect(self.select_candidate)
        self.panel.settings_changed.connect(self.on_settings_changed)
        self._update_roi_label()
        self.panel.set_status("就绪 · 绑定窗口或框选棋盘后开始分析")
        if self.katago.available:
            self.panel.lbl_hint.setText("已检测到 KataGo 模型，可在「AI 引擎」中切换。")
            if self.config.get("engine") == "katago":
                threading.Thread(target=self._warmup_katago, daemon=True).start()

    def _warmup_katago(self):
        """Load the model in the background so the first analysis has no cold-start delay."""
        try:
            self.katago.start()
        except Exception:
            pass

    @property
    def settings(self) -> dict:
        return self.panel.settings()

    def _load_config(self) -> dict:
        defaults = {
            "size": 0, "side": "auto", "engine": "katago",
            "lookahead": True, "interval": 1.4, "debug": False,
            "autoplay": False, "capture_mode": "window", "roi": None, "window_roi": None,
        }
        try:
            if CONFIG_PATH.exists():
                data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                defaults.update({k: v for k, v in data.items() if k in defaults})
        except Exception:
            pass
        return defaults

    def save_config(self):
        data = self.settings
        data["roi"] = list(self.roi) if self.roi else None
        data["window_roi"] = list(self.window_roi) if self.window_roi else None
        try:
            CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _update_roi_label(self):
        if self.window_hwnd:
            label = f"窗口：{self.window_title[:26]}"
            if self.window_roi:
                label += f" · 局部 {self.window_roi[2]}×{self.window_roi[3]}"
            self.panel.set_roi_text(label)
        elif self.roi:
            self.panel.set_roi_text(f"ROI：{self.roi[0]},{self.roi[1]} · {self.roi[2]}×{self.roi[3]}")
        else:
            self.panel.set_roi_text("ROI：未设置（自动全屏）")

    def on_settings_changed(self):
        self.force_refresh = True
        if self.settings["engine"] == "katago" and not self.katago.available and not self.katago.start():
            self.panel.cb_engine.setCurrentIndex(0)
            QMessageBox.information(
                self.panel, "未找到 KataGo",
                "请将 katago.exe、模型文件 (*.bin.gz) 及可选 gtp.cfg 放入程序目录下的 katago/ 文件夹。\n当前继续使用内置离线引擎。",
            )
        self.save_config()

    def begin_calibration(self, mode: str):
        self.selector = RegionSelector(mode)
        if mode == "rect":
            self.selector.rect_selected.connect(self.on_roi_selected)
        elif mode == "quad":
            self.selector.quad_selected.connect(self.on_quad_selected)
        else:
            self.selector.point_clicked.connect(self.on_window_selected)
        self.selector.cancelled.connect(lambda: setattr(self, "selector", None))

    def on_window_selected(self, x: int, y: int):
        px, py = self.scaling.logical_to_physical(x, y)
        hwnd = self.capture.find_window_at(int(px), int(py))
        self.selector = None
        if not hwnd:
            self.panel.set_status("未找到可绑定的窗口")
            return
        self.window_hwnd = hwnd
        self.window_title = self.capture.window_title(hwnd) or f"窗口 {hwnd}"
        self.window_roi = None
        self.roi = None
        self.quad = None
        self.history.reset()
        self._locked_size = None
        self._size_votes = 0
        self.force_refresh = True
        self.auto_calibrate_window()
        self.save_config()
        self._update_roi_label()
        self.panel.set_status(f"已绑定窗口：{self.window_title[:32]}")
        if not self.worker.running:
            self.panel.btn_start.click()

    def auto_calibrate_window(self):
        """Locate the board inside a newly bound window so sidebars/UI don't interfere."""
        if not self.window_hwnd:
            return
        grabbed = self.capture.grab_window(self.window_hwnd)
        if not grabbed:
            return
        frame, _ = grabbed
        det = BoardDetector().detect_auto(frame, (0, 0))
        if det is None or det.confidence < 0.35:
            return
        pts = det.intersections.reshape(-1, 2)
        margin = max(10.0, det.spacing * 0.7)
        x0 = max(0, int(pts[:, 0].min() - margin))
        y0 = max(0, int(pts[:, 1].min() - margin))
        x1 = min(frame.shape[1], int(pts[:, 0].max() + margin))
        y1 = min(frame.shape[0], int(pts[:, 1].max() + margin))
        if x1 - x0 < 120 or y1 - y0 < 120:
            return
        self.window_roi = (x0, y0, x1 - x0, y1 - y0)
        n = det.board.size
        if n in (19, 13, 9):
            self.panel.cb_size.setCurrentIndex([0, 19, 13, 9].index(n))
        self.quad = None

    def on_roi_selected(self, rect: tuple):
        l, t = self.scaling.logical_to_physical(rect[0], rect[1])
        w, h = self.scaling.logical_to_physical(rect[2], rect[3])
        rect = (int(l), int(t), int(w), int(h))
        if self.window_hwnd and self.capture.support_window_capture:
            cx, cy, _, _ = self.capture.window_client_rect(self.window_hwnd)
            self.window_roi = (rect[0] - cx, rect[1] - cy, rect[2], rect[3])
            self.roi = None
        else:
            self.roi = rect
            self.window_roi = None
        self.quad = None
        self.force_refresh = True
        self.save_config()
        self._update_roi_label()
        self.panel.set_status("棋盘区域已标定")
        self.selector = None
        if not self.worker.running:
            self.panel.btn_start.click()

    def on_quad_selected(self, quad: list):
        ox, oy = self.latest_origin
        self.quad = []
        for x, y in quad:
            px, py = self.scaling.logical_to_physical(x, y)
            self.quad.append((px - ox, py - oy))
        self.force_refresh = True
        self.panel.set_status("四点透视标定完成")
        self.selector = None
        if not self.worker.running:
            self.panel.btn_start.click()

    def open_demo(self):
        if self.demo is None:
            self.demo = DemoBoardWindow(np.zeros((19, 19), dtype=np.int8))
            self.demo.closeEvent = self._demo_closed
        self.demo.show()
        self.demo.raise_()
        self.demo.activateWindow()
        try:
            import win32con
            import win32gui

            win32gui.ShowWindow(int(self.demo.winId()), win32con.SW_RESTORE)
            win32gui.SetWindowPos(
                int(self.demo.winId()), win32con.HWND_TOPMOST, 0, 0, 0, 0,
                win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW,
            )
        except Exception:
            pass
        QApplication.processEvents()
        self.window_hwnd = None
        self.window_roi = None
        lbl = self.demo._label
        pos = lbl.mapToGlobal(QPoint(0, 0))
        px, py = self.scaling.logical_to_physical(pos.x(), pos.y())
        pw, ph = self.scaling.logical_to_physical(lbl.width(), lbl.height())
        self.roi = (int(px), int(py), int(pw), int(ph))
        self.quad = None
        self.history.reset()
        self._locked_size = None
        self._size_votes = 0
        self.panel.cb_size.setCurrentIndex(1)  # 19 路
        self._update_roi_label()
        self.force_refresh = True
        self.panel.set_status("演示棋盘已打开，正在识别演示窗口")
        if not self.worker.running:
            self.panel.btn_start.click()

    def _demo_closed(self, event):
        self.demo = None
        event.accept()

    def lock_auto_size(self, new_size: int) -> bool:
        """Hysteresis for auto board-size: a change needs 3 consecutive confirmations.

        Returns True when the caller should skip this frame (size not yet confirmed).
        """
        if new_size == self._locked_size:
            self._size_votes = 0
            return False
        self._size_votes += 1
        if self._size_votes >= 3:
            self._locked_size = new_size
            self._size_votes = 0
            self.history.reset(new_size)
            return False
        return True

    def resolve_side(self, board: Board) -> int:
        mode = self.settings["side"]
        if mode == "black":
            return BLACK
        if mode == "white":
            return WHITE
        # Auto: multi-source vote (move diff > last-move marker > stone counts)
        hint = infer_turn(self._last_grid_for_turn, board.grid,
                          getattr(self.current_detection, "last_move", None) if self.current_detection else None)
        return hint.color

    def set_running(self, running: bool):
        self.worker.running = running
        self.force_refresh = True
        if running and not self.worker.isRunning():
            self.worker.start()
        self.panel.set_status("实时分析中..." if running else "已暂停")
        if not running:
            self.overlay.clear()
            self._overlay_point = None

    def _desktop_capture_rect(self) -> tuple[int, int, int, int]:
        if self.window_hwnd and self.window_roi:
            cx, cy, _, _ = self.capture.window_client_rect(self.window_hwnd)
            wx, wy, w, h = self.window_roi
            return (cx + wx, cy + wy, w, h)
        return self.roi or self.capture.monitor_rect

    def _mask_panel_region(self, frame, origin):
        """Mask our own panel (and overlay) out of the frame: their UI lines pollute
        grid fitting in WGC captures, which include overlapping windows."""
        try:
            if frame is None or frame.ndim != 3:
                return frame
            fh, fw = frame.shape[:2]
            g = self.panel.frameGeometry()
            tl = self.panel.mapToGlobal(QPoint(0, 0))
            br = self.panel.mapToGlobal(QPoint(g.width(), g.height()))
            x0, y0 = self.scaling.logical_to_physical(tl.x(), tl.y())
            x1, y1 = self.scaling.logical_to_physical(br.x(), br.y())
            fx0 = max(0, int(x0 - origin[0]))
            fy0 = max(0, int(y0 - origin[1]))
            fx1 = min(fw, int(x1 - origin[0]))
            fy1 = min(fh, int(y1 - origin[1]))
            if fx1 - fx0 > 4 and fy1 - fy0 > 4:
                region = frame[fy0:fy1, fx0:fx1]
                med = [int(np.median(region[:, :, c])) for c in range(3)]
                frame[fy0:fy1, fx0:fx1] = med
        except Exception:
            pass
        return frame

    @pyqtSlot()
    def capture_frame(self):
        """Capture on the GUI thread; the overlay is never hidden, so it cannot flicker."""
        try:
            if self.window_hwnd and self.settings["capture_mode"] == "window":
                if not self.capture.is_window_valid(self.window_hwnd):
                    # Re-lock: the game client may have been restarted with the same title
                    hwnd = self.capture.find_window_by_title(self.window_title)
                    if hwnd:
                        self.window_hwnd = hwnd
                    else:
                        self.panel.set_status("对局窗口已关闭，回退桌面截屏")
                grabbed = self.capture.grab_window_any(self.window_hwnd) if self.capture.is_window_valid(self.window_hwnd) else None
                if grabbed:
                    self.latest_frame, self.latest_origin = self._mask_panel_region(grabbed[0], grabbed[1]), grabbed[1]
                    return
            rect = self._desktop_capture_rect()
            frame = self.capture.grab(rect)
            self.latest_frame = self._mask_panel_region(frame, (rect[0], rect[1]))
            self.latest_origin = (rect[0], rect[1])
        except Exception as exc:
            self.panel.set_status(f"截屏异常：{exc}")

    def on_result(self, data: dict):
        if data.get("pending"):
            return
        if data.get("clear_overlay"):
            self.overlay.clear()
        if data.get("error"):
            self.panel.set_status(data["error"])
            self.panel.lbl_best.setText("推荐：--")
            return
        det = data["detection"]
        # The overlay is never hidden during capture; ignore a single stone->empty
        # discrepancy at the suggested intersection (ring/preview artifact).
        if self._last_stable_grid is not None and self._overlay_point is not None:
            ref = self._last_stable_grid
            if ref.shape == det.board.grid.shape:
                diff = np.argwhere(det.board.grid != ref)
                if len(diff) == 1:
                    gy, gx = int(diff[0, 0]), int(diff[0, 1])
                    if ref[gy, gx] != EMPTY and det.board.grid[gy, gx] == EMPTY:
                        px, py = det.intersections[gy, gx]
                        if (abs(px - self._overlay_point[0]) < det.spacing * 0.6
                                and abs(py - self._overlay_point[1]) < det.spacing * 0.6):
                            det.board.grid[gy, gx] = ref[gy, gx]
        suggestions = data["suggestions"]
        side = data["side"]
        self.current_detection = det
        self.current_suggestions = suggestions
        if self.selected_candidate_idx >= len(suggestions):
            self.selected_candidate_idx = 0
        board = det.board
        b, w = board.stone_counts()

        # Legal-candidate switching (ko / forbidden points)
        suggestions, switched = self.syncer.filter_legal(board, suggestions)
        if switched:
            self.panel.set_status("首选点不合法（劫/禁着点），已切换次优候选")

        # Terminal / stillness watch: pause autoplay when the board stops changing
        if self._last_stable_grid is not None and np.array_equal(self._last_stable_grid, board.grid):
            self._unchanged_cycles += 1
        else:
            self._unchanged_cycles = 0
            self._last_stable_grid = board.grid.copy()
        still = self._unchanged_cycles >= 10

        self.history.update(board, suggestions, side)
        if suggestions:
            top = suggestions[0]
            self.history.note_suggestion(top.winrate, side, top.reason)
        self.panel.show_analysis(
            b, w, det.confidence, suggestions, data["elapsed_ms"], data["engine"],
            extra=f"· {board.size}路", winrates=self.history.winrate_series(),
        )
        if still:
            self.panel.set_status("局面已 14 秒无变化：识别继续，仅暂停自动落子")
        elif not switched:
            self.panel.set_status("实时分析中...")
        self._last_grid_for_turn = board.grid.copy()

        s = self.settings
        self.overlay.set_debug_points(det.intersections.reshape(-1, 2) if s["debug"] else None,
                                      det.intersections.shape[0])
        if suggestions:
            self._show_overlay(suggestions[self.selected_candidate_idx], det, data["elapsed_ms"])
            if s["autoplay"] and self.selected_candidate_idx == 0 and not still:
                best = suggestions[0]
                if self._failed_points.get((best.x, best.y, best.color), 0) >= 3:
                    self.panel.set_status(f"{best.sgf} 多次点击未生效，已暂停自动落子该点")
                else:
                    px, py = det.intersections[best.y, best.x]
                    self.autoplay_click(best, float(px), float(py))
        else:
            self.overlay.clear()

    def _show_overlay(self, suggestion, det, elapsed_ms: float):
        px, py = det.intersections[suggestion.y, suggestion.x]
        sub = f"{suggestion.reason} · 置信 {suggestion.confidence:.0%} · {elapsed_ms:.0f}ms"
        self._overlay_point = (float(px), float(py))
        self.overlay.show_suggestion(float(px), float(py),
                                     f"推荐 {'黑' if suggestion.color == 1 else '白'} {suggestion.sgf}",
                                     sub, suggestion.color)

    def select_candidate(self, idx: int):
        self.selected_candidate_idx = idx
        if self.current_detection and idx < len(self.current_suggestions):
            self._show_overlay(self.current_suggestions[idx], self.current_detection, 0.0)

    def export_sgf(self, path: str):
        ok = self.history.save(path)
        self.panel.set_status(f"SGF 已导出：{Path(path).name}" if ok else "SGF 导出失败")

    def autoplay_click(self, suggestion, px: float, py: float):
        now = time.perf_counter()
        key = (suggestion.sgf, self.current_detection.board.grid.tobytes() if self.current_detection else b"")
        if now - self._last_click_time < 4.0 or key == self._last_click_key:
            return
        self._last_click_time = now
        self._last_click_key = key
        self._click_and_verify(suggestion, px, py, auto=True)

    def apply_suggestion(self):
        if not self.current_suggestions or self.current_detection is None:
            return
        best = self.current_suggestions[self.selected_candidate_idx]
        if self.demo is not None:
            self.demo.play_at(best.x, best.y, best.color)
            self.force_refresh = True
            self.panel.set_status(f"演示棋盘已落子 {best.sgf}")
            return
        px, py = self.current_detection.intersections[best.y, best.x]
        self._click_and_verify(best, float(px), float(py), auto=False)

    def _click_and_verify(self, suggestion, px: float, py: float, auto: bool):
        import pyautogui

        self._pending_verify = (suggestion.x, suggestion.y, suggestion.color,
                                self.current_detection.board.size if self.current_detection else 0)
        pyautogui.click(int(round(px)), int(round(py)))
        self.panel.set_status(f"已点击 {suggestion.sgf}，等待落子确认...")
        QTimer.singleShot(900, self.verify_click)

    def verify_click(self):
        if not self._pending_verify:
            return
        x, y, color, size = self._pending_verify
        self._pending_verify = None
        self.capture_frame()
        frame, origin = self.latest_frame, self.latest_origin
        if frame is None:
            return
        det = (BoardDetector(size).detect(frame, origin, self.quad) if size in (9, 13, 19)
               else BoardDetector().detect_auto(frame, origin, self.quad))
        ok = det is not None and int(det.board.grid[y, x]) == color
        if ok:
            self._failed_points[(x, y, color)] = 0
            self.panel.set_status("落子已确认")
        else:
            self._failed_points[(x, y, color)] = self._failed_points.get((x, y, color), 0) + 1
            self.panel.set_status("未检测到落子变化（可能动画未结束或点击未生效）")

    def shutdown(self):
        self.worker.stop()
        self.katago.close()
        self.book.close()
        self.capture.close()
        self.save_config()


def _install_crash_log():
    """Write native crashes / uncaught exceptions to crash.log next to main.py."""
    import faulthandler
    import traceback

    log_path = ROOT / "crash.log"
    try:
        log = open(log_path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    log.write(f"\n===== session start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    faulthandler.enable(log, all_threads=True)

    def _hook(tp, val, tb):
        log.write("UNCAUGHT EXCEPTION:\n")
        traceback.print_exception(tp, val, tb, file=log)
        sys.__excepthook__(tp, val, tb)

    sys.excepthook = _hook


def main():
    _install_crash_log()
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    controller = GoMasterController()
    app.aboutToQuit.connect(controller.shutdown)
    controller.panel.show()
    try:
        import win32con
        import win32gui

        hwnd = int(controller.panel.winId())
        win32gui.RegisterHotKey(hwnd, 1, 0x4000 | win32con.MOD_ALT, win32con.VK_F2)
        win32gui.RegisterHotKey(hwnd, 2, 0x4000 | win32con.MOD_ALT, win32con.VK_F3)
        orig_event = controller.panel.winEvent

        def win_event(msg, wparam, lparam):
            if msg == win32con.WM_HOTKEY:
                if wparam == 1:
                    controller.panel.btn_start.click()
                elif wparam == 2:
                    controller.begin_calibration("rect")
                return True
            return orig_event(msg, wparam, lparam)

        controller.panel.winEvent = win_event
    except Exception:
        pass
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
