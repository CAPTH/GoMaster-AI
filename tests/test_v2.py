"""Regression tests for the v2 optimization modules:
red-marker detection, multi-source turn inference, engine syncer fallback,
and KataGo analyze key-value command.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.board import BLACK, EMPTY, WHITE, Board
from engine.syncer import EngineSyncer
from vision.detector import BoardDetector
from vision.synthetic import render_board_image
from vision.turn import infer_turn


class LastMoveMarkerTest(unittest.TestCase):
    def test_last_move_detected(self):
        grid = np.zeros((9, 9), dtype=np.int32)
        grid[3, 3] = BLACK
        grid[4, 4] = WHITE
        grid[5, 5] = BLACK  # last move, marked in red
        img = render_board_image(grid, last_move=(5, 5))
        det = BoardDetector(9).detect(img)
        self.assertIsNotNone(det)
        self.assertTrue(np.array_equal(det.board.grid, grid))
        self.assertEqual(det.last_move, (5, 5))

    def test_no_marker_no_last_move(self):
        grid = np.zeros((9, 9), dtype=np.int32)
        grid[2, 2] = WHITE
        img = render_board_image(grid)
        det = BoardDetector(9).detect(img)
        self.assertIsNotNone(det)
        self.assertIsNone(det.last_move)


class TurnInferenceTest(unittest.TestCase):
    def test_diff_signal(self):
        prev = np.zeros((9, 9), dtype=np.int32)
        grid = prev.copy()
        grid[4, 4] = BLACK
        hint = infer_turn(prev, grid)
        self.assertEqual(hint.color, WHITE)
        self.assertEqual(hint.source, "落子差分")

    def test_marker_signal(self):
        grid = np.zeros((9, 9), dtype=np.int32)
        grid[4, 4] = WHITE
        hint = infer_turn(None, grid, last_move=(4, 4))
        self.assertEqual(hint.color, BLACK)
        self.assertEqual(hint.source, "最后一手标记")

    def test_counts_fallback(self):
        grid = np.zeros((9, 9), dtype=np.int32)
        grid[0, 0] = BLACK
        grid[0, 1] = BLACK
        grid[1, 0] = WHITE
        hint = infer_turn(None, grid)
        self.assertEqual(hint.color, WHITE)
        self.assertEqual(hint.source, "子数")

    def test_diff_beats_counts(self):
        prev = np.zeros((9, 9), dtype=np.int32)
        grid = prev.copy()
        grid[4, 4] = WHITE  # white just moved, but black still leads on counts
        grid[0, 0] = BLACK
        hint = infer_turn(prev, grid)
        self.assertEqual(hint.color, BLACK)


class _FakeKata:
    version = "2.0-test"

    def __init__(self, raise_exc=False, empty=False, good=False):
        self.raise_exc = raise_exc
        self.empty = empty
        self.good = good
        self.calls = 0

    def suggest_moves(self, board, color, top_k=5, time_limit=1.5):
        self.calls += 1
        if self.raise_exc:
            raise RuntimeError("boom")
        if self.good:
            from engine.ai import MoveSuggestion
            return [MoveSuggestion(x=5, y=5, color=color, sgf="ff", score=1.0,
                                   winrate=0.5, confidence=1.0, reason="fake")]
        return []


class SyncerFallbackTest(unittest.TestCase):
    def _board(self):
        b = Board(9)
        return b

    def test_katago_ok(self):
        fake = _FakeKata(good=True)
        s = EngineSyncer(fake)
        out, name = s.suggest(self._board(), BLACK, use_katago=True)
        self.assertEqual(fake.calls, 1)
        self.assertIn("KataGo", name)

    def test_katago_exception_falls_back(self):
        s = EngineSyncer(_FakeKata(raise_exc=True))
        out, name = s.suggest(self._board(), BLACK, use_katago=True)
        self.assertEqual(s.last_engine, "内置启发式")
        self.assertIn("回退", s.last_error)
        self.assertTrue(out)

    def test_katago_empty_falls_back(self):
        s = EngineSyncer(_FakeKata(empty=True))
        out, name = s.suggest(self._board(), BLACK, use_katago=True)
        self.assertEqual(s.last_engine, "内置启发式")
        self.assertTrue(out)

    def test_filter_legal_marks_switch(self):
        from engine.ai import MoveSuggestion
        b = Board(9)
        b.grid[0, 0] = BLACK
        b.grid[1, 0] = WHITE  # (0,0) black stone has 1 liberty at (0,1)? no—(1,0) is white; black (0,0) liberties: (0,1) only if empty
        # Make (0,0) suicidal for black? Hard; instead use occupied point as first suggestion.
        legal_pt = (5, 5)
        s_bad = MoveSuggestion(x=0, y=0, color=BLACK, sgf="aa", score=9, winrate=0.5, confidence=0.9, reason="bad")
        s_good = MoveSuggestion(x=legal_pt[0], y=legal_pt[1], color=BLACK, sgf="ff", score=1, winrate=0.5, confidence=0.1, reason="good")
        b.grid[0, 0] = EMPTY
        b.grid[0, 0] = WHITE  # occupied by white → black playing (0,0) illegal
        s = EngineSyncer(_FakeKata())
        filtered, switched = s.filter_legal(b, [s_bad, s_good])
        self.assertTrue(switched)
        self.assertEqual(filtered[0].x, 5)
        self.assertIn("次优", filtered[0].reason)
        self.assertEqual(s_good.reason, "good")  # cached objects must stay clean


class KataAnalyzeCommandTest(unittest.TestCase):
    """Ensure _analyze writes a valid kata-analyze command and parses its stream."""

    def _engine(self, lines):
        from engine.katago import KataGoEngine

        eng = KataGoEngine.__new__(KataGoEngine)
        eng._to_move_color = BLACK
        eng._board_size = 19
        eng._winrate_black = True
        eng.version = "test"
        eng._pondering = False
        eng.remote_cfg = None
        written = []

        class FakeProc:
            stdin = type("S", (), {"write": staticmethod(lambda t: written.append(t)),
                                   "flush": staticmethod(lambda: None)})()

        eng.proc = FakeProc()
        it = iter(["="] + lines + [""])

        class FakeQueue:
            def get(self, timeout=None):
                return next(it)

        eng._lines = FakeQueue()
        return eng, written

    def test_command_format(self):
        eng, written = self._engine(["info move D4 winrate 0.55 visits 900 scoreLead 1.2"])
        out = eng._analyze("B", top_k=3, time_limit=1.5)
        cmd = written[0].strip()
        self.assertTrue(cmd.startswith("kata-analyze B "))
        self.assertIn("maxmoves 3", cmd)
        self.assertNotIn("maxVisits", cmd)
        self.assertNotIn("maxTime", cmd)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].sgf.upper(), "D4")

    def test_multiple_moves_per_info_line(self):
        eng, _ = self._engine([
            "info move D4 winrate 0.55 visits 900 scoreLead 1.2 "
            "info move Q16 winrate 0.53 visits 600 scoreLead 0.8 "
            "info move Q4 winrate 0.51 visits 300 scoreLead 0.4"
        ])
        out = eng._analyze("B", top_k=3, time_limit=0.1)
        self.assertEqual([m.sgf for m in out], ["D4", "Q16", "Q4"])
        self.assertEqual([m.details["visits"] for m in out], [900, 600, 300])

    def test_remote_mode_uses_socket(self):
        eng, _ = self._engine(["info move D4 winrate 0.55 visits 900 scoreLead 1.2"])
        eng.proc = None
        eng.remote_cfg = {"host": "127.0.0.1", "port": 9494}
        sent = []

        class FakeSock:
            def sendall(self, data):
                sent.append(data.decode("utf-8"))

        eng._sock = FakeSock()
        out = eng._analyze("B", top_k=2, time_limit=0.1)
        self.assertEqual(len(out), 1)
        self.assertTrue(sent[0].startswith("kata-analyze B "))


class OpeningBookTest(unittest.TestCase):
    def test_pro_index_and_fallback(self):
        from engine.board import BLACK, WHITE, Board
        from engine.opening_book import OpeningBook

        book = OpeningBook()
        self.assertGreater(book.games, 1000)
        self.assertGreater(book.position_count, 10000)

        # Empty 19x19 board is a common pro opening position -> instant book move
        b = Board(19)
        mv = book.suggest(b, BLACK)
        self.assertIsNotNone(mv)
        self.assertTrue(b.is_legal(mv.x, mv.y, BLACK))
        self.assertIn("棋谱", mv.reason)

        # Weird mid-board position -> out of book, AI takes over
        weird = Board(19)
        for x, y, c in [(0, 0, BLACK), (1, 0, WHITE), (0, 1, WHITE),
                        (18, 18, BLACK), (17, 18, WHITE), (18, 17, WHITE)]:
            weird.grid[y, x] = c
        self.assertIsNone(book.suggest(weird, BLACK))
        book.close()

    def test_corrupt_db_degrades_gracefully(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import engine.opening_book as ob

        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.db"
            bad.write_bytes(b"not a sqlite database" * 100)
            with patch.object(ob, "DB", bad):
                book = ob.OpeningBook()
                self.assertEqual(book.games, 0)
                self.assertEqual(book.position_count, 0)
                self.assertEqual(book.lookup(Board(19), BLACK), [])
                book.close()

    def test_lookup_from_worker_thread(self):
        import threading

        from engine.board import BLACK, Board
        from engine.opening_book import OpeningBook

        book = OpeningBook()
        err = []

        def worker():
            try:
                mv = book.suggest(Board(19), BLACK)
                self.assertIsNotNone(mv)
            except Exception as exc:
                err.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        self.assertEqual(err, [])
        book.close()


class FrameChangeTest(unittest.TestCase):
    def test_single_new_stone_is_detected(self):
        import numpy as np

        from engine.worker import frame_changed

        ref = np.zeros((67, 120), dtype=np.int16)
        self.assertFalse(frame_changed(ref.copy(), ref))
        small = ref.copy()
        small[30:34, 60:64] = 100  # one stone: ~0.2% of pixels, mean diff ~0.4
        self.assertTrue(frame_changed(small, ref))


class UiRegressionTest(unittest.TestCase):
    def test_click_and_verify_schedules_timer(self):
        from unittest.mock import patch

        import main
        from engine.ai import MoveSuggestion

        ctrl = main.GoMasterController.__new__(main.GoMasterController)
        ctrl._pending_verify = None
        ctrl.panel = SimpleNamespace(set_status=lambda text: None)
        ctrl.current_detection = SimpleNamespace(board=Board(19))
        mv = MoveSuggestion(x=3, y=15, color=BLACK, sgf="D4", score=1.0,
                            winrate=0.5, confidence=1.0, reason="test")
        with patch("pyautogui.click") as click, patch.object(main.QTimer, "singleShot") as shot:
            ctrl._click_and_verify(mv, 100.0, 200.0, auto=False)
        click.assert_called_once_with(100, 200)
        shot.assert_called_once()
        self.assertEqual(ctrl._pending_verify[:3], (3, 15, BLACK))

    def test_overlay_converts_physical_to_logical(self):
        from PyQt5.QtCore import QRect
        from PyQt5.QtWidgets import QApplication

        from ui.overlay import SuggestionOverlay

        app = QApplication.instance() or QApplication([])
        overlay = SuggestionOverlay()
        fake_screen = SimpleNamespace(
            geometry=lambda: QRect(0, 0, 1920, 1080),
            devicePixelRatio=lambda: 2.0,
        )
        with patch.object(overlay, "screen", return_value=fake_screen):
            overlay.show_suggestion(200, 400, "推荐 黑 D4", "sub", BLACK)
            overlay.set_debug_points(np.array([[200, 400], [400, 600]], dtype=np.float32))
        self.assertEqual(overlay._point, (100.0, 200.0))
        np.testing.assert_allclose(overlay._debug_points, [[100, 200], [200, 300]])
        overlay.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
