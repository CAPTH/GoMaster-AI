import unittest

import numpy as np

from engine.board import BLACK, WHITE
from engine.ai import suggest_moves
from vision.detector import BoardDetector
from vision.synthetic import render_board_image


class DetectorTest(unittest.TestCase):
    def _check(self, size, stones, **kwargs):
        grid = np.zeros((size, size), dtype=np.int8)
        for x, y, c in stones:
            grid[y, x] = c
        img = render_board_image(grid, **kwargs)
        result = BoardDetector(size).detect(img, (100, 50))
        self.assertIsNotNone(result)
        self.assertTrue(np.array_equal(result.board.grid, grid))
        return result

    def test_empty_and_stones_19(self):
        stones = [(3, 3, BLACK), (15, 15, WHITE), (9, 9, BLACK), (8, 9, WHITE), (10, 9, BLACK)]
        self._check(19, [])
        r = self._check(19, stones)
        self.assertGreater(r.confidence, 0.4)
        self.assertEqual(r.intersections.shape, (19, 19, 2))
        self.assertAlmostEqual(r.intersections[0, 0, 0], 152, delta=3)  # origin 100 + margin 52

    def test_rotation_and_wood_tones(self):
        stones = [(3, 3, BLACK), (15, 15, WHITE), (9, 9, BLACK)]
        self._check(19, stones, angle=3.0)
        self._check(19, stones, wood=(170, 126, 78))
        self._check(19, stones, spacing=28)

    def test_small_board(self):
        self._check(9, [(2, 2, BLACK), (6, 6, WHITE), (4, 4, BLACK)], spacing=52)
        self._check(13, [(3, 3, BLACK), (9, 9, WHITE)], spacing=42)


class EngineTest(unittest.TestCase):
    def test_capture_priority(self):
        from engine.board import Board

        b = Board(9)
        # White at (3,2) in atari at (3,1)
        for x, y, c in [(2, 2, BLACK), (3, 2, WHITE), (3, 3, BLACK),
                        (2, 3, BLACK), (1, 2, BLACK), (4, 2, BLACK)]:
            b.play(x, y, c)
        moves = suggest_moves(b, BLACK, 1)
        self.assertEqual((moves[0].x, moves[0].y), (3, 1))
        self.assertIn("提子", moves[0].reason)

    def test_opening_returns_legal_move(self):
        from engine.board import Board

        b = Board(19)
        moves = suggest_moves(b, BLACK, 3)
        self.assertEqual(len(moves), 3)
        for m in moves:
            self.assertTrue(b.is_legal(m.x, m.y, BLACK))


if __name__ == "__main__":
    unittest.main()
