import io
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine.board import BLACK, WHITE, Board
from engine.history import GameHistory
from engine.katago import KataGoEngine
from vision.detector import BoardDetector
from vision.synthetic import render_board_image


class HistoryTest(unittest.TestCase):
    def test_move_inference_and_sgf(self):
        b1 = Board(9)
        b2 = Board(9)
        b2.play(2, 2, BLACK)
        b3 = Board(9)
        b3.play(2, 2, BLACK)
        b3.play(6, 6, WHITE)

        h = GameHistory(9)
        h.update(b1)
        h.note_suggestion(0.62, BLACK, "布局要点")
        self.assertTrue(h.update(b2))
        self.assertEqual(len(h.moves), 1)
        self.assertEqual(h.moves[0].sgf, "C7")
        self.assertAlmostEqual(h.moves[0].winrate_black, 0.62)
        h.note_suggestion(0.30, WHITE, "侵消")
        self.assertTrue(h.update(b3))
        self.assertEqual(len(h.moves), 2)
        self.assertAlmostEqual(h.moves[1].winrate_black, 0.70)
        sgf = h.to_sgf()
        self.assertIn("SZ[9]", sgf)
        self.assertIn(";B[cc]", sgf)
        self.assertIn(";W[gg]", sgf)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "game.sgf"
            self.assertTrue(h.save(p))
            self.assertIn(";B[cc]", p.read_text(encoding="utf-8"))

    def test_reset_on_external_change(self):
        h = GameHistory(9)
        b = Board(9)
        h.update(b)
        h.note_suggestion(0.5, BLACK)
        b.play(2, 2, BLACK)
        h.update(b)
        self.assertEqual(len(h.moves), 1)
        b2 = Board(9)
        for y in range(4):
            for x in range(4):
                b2.play(x, y, BLACK if (x + y) % 2 == 0 else WHITE)
        h.update(b2)
        self.assertEqual(len(h.moves), 0)


class AutoSizeTest(unittest.TestCase):
    def test_detect_auto(self):
        for n in (9, 13, 19):
            g = np.zeros((n, n), dtype=np.int8)
            g[2, 2] = BLACK
            g[n - 3, n - 3] = WHITE
            img = render_board_image(g, spacing=38)
            r = BoardDetector().detect_auto(img)
            self.assertIsNotNone(r)
            self.assertEqual(r.board.size, n)
            self.assertTrue(np.array_equal(r.board.grid, g))
            self.assertGreater(r.line_score, 0.4)


class KataGoParseTest(unittest.TestCase):
    def test_kata_analyze_stream(self):
        eng = KataGoEngine(folder=Path(tempfile.gettempdir()) / "nonexistent_katago")
        eng.proc = SimpleNamespace(stdin=io.StringIO())
        eng._lines = queue.Queue()
        for msg in [
            "=",
            "info move D4 visits 120 winrate 0.61 scoreLead 2.3 info move Q4 visits 80 winrate 0.58 scoreLead 1.1",
            "info rootInfo visits 200",
            "",  # blank line terminates kata-analyze response
        ]:
            eng._lines.put(msg)
        eng._board_size = 19
        eng._to_move_color = BLACK
        eng._winrate_black = True
        moves = eng._analyze("B", 2, 0.1)
        self.assertEqual(len(moves), 2)
        self.assertEqual(moves[0].sgf, "D4")
        self.assertAlmostEqual(moves[0].winrate, 0.61)
        self.assertEqual(moves[0].details["visits"], 120)
        self.assertEqual(moves[1].sgf, "Q4")
        self.assertEqual(moves[1].details["visits"], 80)

        # White to move with black-perspective winrate -> inverted
        eng._lines = queue.Queue()
        eng._lines.put("=")
        eng._lines.put("info move D4 visits 120 winrate 0.61 scoreLead 2.3")
        eng._lines.put("")
        eng._to_move_color = WHITE
        eng._board_size = 19
        moves = eng._analyze("W", 1, 0.1)
        self.assertAlmostEqual(moves[0].winrate, 0.39)


if __name__ == "__main__":
    unittest.main()
