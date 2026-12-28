"""Background analysis thread: capture -> detection -> cache -> engine suggestions."""

from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from vision.detector import BoardDetector


def frame_changed(small: np.ndarray, ref_small: np.ndarray) -> bool:
    """True if the 1/16 downsampled frame changed enough to warrant re-detection.

    A single stone covers ~0.1% of downsampled pixels, so the mean difference
    alone (~0.1) can never exceed a noise-safe threshold; combine it with the
    ratio of strongly-changed pixels so one new stone is still detected.
    """
    if small.shape != ref_small.shape:
        return True
    diff = np.abs(small - ref_small)
    return float(diff.mean()) >= 2.0 or float((diff > 14).mean()) >= 0.0006


class AnalysisWorker(QThread):
    result = pyqtSignal(dict)
    request_capture = pyqtSignal()

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.running = False
        self._stop = False

    def stop(self):
        self._stop = True
        self.wait(3000)

    def run(self):
        c = self.controller
        last_grid = None
        stable_count = 0
        prev_det = None       # last successful DetectionResult (for tracking)
        prev_origin = None
        ref_small = None      # downsampled frame that produced prev_det (change detection)
        analysis_cache: OrderedDict[bytes, tuple] = OrderedDict()  # LRU of analyses
        while not self._stop:
            if not self.running:
                self.msleep(80)
                ref_small = None
                continue
            t0 = time.perf_counter()
            try:
                s = c.settings
                self.request_capture.emit()
                frame = c.latest_frame
                origin = c.latest_origin
                if frame is None:
                    raise RuntimeError("屏幕捕获为空")
                # Lightweight change detection on a 1/16 downsample (~1ms).
                small = frame[::16, ::16].astype(np.int16)
                unchanged = (ref_small is not None and not frame_changed(small, ref_small))
                if unchanged and prev_det is not None and prev_origin == origin and stable_count >= 2:
                    key = prev_det.board.grid.tobytes() + str(prev_det.board.size).encode()
                    cached = analysis_cache.get(key)
                    if cached is not None:
                        analysis_cache.move_to_end(key)
                        suggestions, engine_name, side = cached
                        self.result.emit({
                            "detection": prev_det,
                            "suggestions": suggestions,
                            "side": side,
                            "engine": engine_name,
                            "origin": origin,
                            "elapsed_ms": (time.perf_counter() - t0) * 1000,
                        })
                    self.msleep(150)  # nothing changed: poll quickly, avoid overlay flicker
                    continue
                size = s["size"]
                det = None
                # Fast path: refine the previous grid locally instead of full re-fit
                if prev_det is not None and prev_origin == origin:
                    n = prev_det.board.size
                    if size in (0, n):
                        xs = prev_det.intersections[0, :, 0] - prev_origin[0]
                        ys = prev_det.intersections[:, 0, 1] - prev_origin[1]
                        det = BoardDetector(n).detect_tracked(frame, origin, xs, ys, prev_det.spacing)
                if det is None:
                    if size == 0:
                        det = BoardDetector().detect_auto(frame, origin, c.quad)
                        if det is not None and c.lock_auto_size(det.board.size):
                            det = None  # size change needs consecutive confirmations
                    else:
                        det = BoardDetector(size).detect(frame, origin, c.quad)
                if det is None:
                    prev_det = None
                    self.result.emit({"clear_overlay": True,
                                      "error": "未识别到棋盘网格，请重新绑定窗口/框选或切换路数",
                                      "elapsed_ms": (time.perf_counter() - t0) * 1000})
                else:
                    prev_det = det
                    prev_origin = origin
                    ref_small = small
                    grid_bytes = det.board.grid.tobytes() + str(det.board.size).encode()
                    if grid_bytes == last_grid:
                        stable_count = min(3, stable_count + 1)
                    else:
                        last_grid = grid_bytes
                        stable_count = 1
                    if stable_count >= 2 or c.force_refresh:
                        force = c.force_refresh
                        c.force_refresh = False
                        cached = None if force else analysis_cache.get(grid_bytes)
                        if cached is not None:
                            analysis_cache.move_to_end(key)
                            suggestions, engine_name, side = cached
                        else:
                            side = c.resolve_side(det.board)
                            suggestions, engine_name = c.syncer.suggest(
                                det.board, side,
                                use_katago=(s["engine"] == "katago"),
                                top_k=5,
                                time_limit=min(2.5, max(0.8, s["interval"] + 0.4)),
                                lookahead=s["lookahead"],
                            )
                            book_hit = c.book.suggest(det.board, side)
                            if book_hit is not None:
                                # Pro-book line shown alongside the engine move;
                                # the engine's top choice stays the primary pick.
                                if not any(s.sgf == book_hit.sgf for s in suggestions):
                                    suggestions = suggestions + [book_hit]
                                engine_name = engine_name + "+棋谱"
                            analysis_cache[grid_bytes] = (suggestions, engine_name, side)
                            if len(analysis_cache) > 16:
                                analysis_cache.popitem(last=False)
                        self.result.emit({
                            "detection": det,
                            "suggestions": suggestions,
                            "side": side,
                            "engine": engine_name,
                            "origin": origin,
                            "elapsed_ms": (time.perf_counter() - t0) * 1000,
                        })
                        # Keep KataGo searching this position while the opponent
                        # thinks; the next suggest inherits the warm search tree.
                        if engine_name != "OpeningBook" and s["engine"] == "katago" and c.katago.available:
                            c.katago.ponder(side)
                    else:
                        self.result.emit({"pending": True})
            except Exception as exc:
                self.result.emit({"error": f"分析异常：{exc}",
                                  "elapsed_ms": (time.perf_counter() - t0) * 1000})
            # After a board change, poll quickly until the new position stabilizes;
            # otherwise keep the configured analysis interval.
            delay = 0.3 if stable_count < 2 else max(0.8, float(c.settings["interval"]))
            waited = 0.0
            while waited < delay and not self._stop:
                self.msleep(50)
                waited += 0.05
