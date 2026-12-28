"""End-to-end smoke test: demo board -> screen capture -> detection -> AI -> overlay."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from engine.board import BLACK, WHITE
from main import GoMasterController

results = []


def main():
    app = QApplication(sys.argv)
    ctrl = GoMasterController()
    ctrl.save_config = lambda: None  # keep user config untouched during tests
    ctrl.open_demo()
    demo = ctrl.demo
    assert demo is not None
    # Place a small tactical position on the demo board
    for x, y, c in [(3, 3, BLACK), (15, 15, WHITE), (9, 9, BLACK),
                    (8, 9, WHITE), (10, 9, BLACK), (9, 10, WHITE)]:
        demo.grid[y, x] = c
    demo._render()
    app.processEvents()

    armed = [False]

    def on_result(data):
        if "detection" in data and data.get("suggestions"):
            if not armed[0]:
                # Cold start: the first cycle may run before the demo window finishes
                # painting, and its (possibly wrong) result lands seconds later once
                # KataGo answers. Start the clean measurement window after it.
                armed[0] = True
                QTimer.singleShot(1500, lambda: globals().__setitem__("results", []))
                return
            det = data["detection"]
            equal = bool(np.array_equal(det.board.grid, demo.grid))
            best = data["suggestions"][0]
            print(
                f"[E2E] detected={det.board.stone_counts()} match={equal} "
                f"conf={det.confidence:.2f} best={best.sgf}({best.reason}) "
                f"overlay_visible={ctrl.overlay.isVisible()} elapsed={data['elapsed_ms']:.0f}ms"
            )
            if results is not None:
                results.append((equal, det.board.is_legal(best.x, best.y, best.color)))

    ctrl.worker.result.connect(on_result)
    ctrl.set_running(True)
    QTimer.singleShot(10000, app.quit)
    app.exec_()
    ctrl.shutdown()
    assert len(results) >= 2, f"Expected multiple analysis results, got {len(results)}"
    assert all(ok and legal for ok, legal in results), f"Mismatch/illegal move: {results}"
    print(f"[E2E] PASS: {len(results)} analysis cycles, board matched and suggestions legal")


if __name__ == "__main__":
    main()
