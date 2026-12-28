import unittest

from engine.board import (
    BLACK, WHITE, Board, coord_to_sgf, coord_to_sgf_ff, sgf_ff_to_coord, sgf_to_coord,
)


class BoardRulesTest(unittest.TestCase):
    def test_coordinates(self):
        self.assertEqual(coord_to_sgf(3, 15, 19), "D4")
        self.assertEqual(sgf_to_coord("D4", 19), (3, 15))
        self.assertEqual(coord_to_sgf(18, 0, 19), "T19")
        self.assertEqual(sgf_to_coord("A1", 9), (0, 8))

    def test_sgf_ff4_coordinates(self):
        self.assertEqual(coord_to_sgf_ff(15, 3, 19), "pd")
        self.assertEqual(sgf_ff_to_coord("pd"), (15, 3))
        self.assertEqual(coord_to_sgf_ff(3, 15, 19), "dp")
        self.assertEqual(sgf_ff_to_coord("dp"), (3, 15))
        self.assertEqual(coord_to_sgf_ff(0, 18, 19), "as")
        self.assertEqual(sgf_ff_to_coord("as"), (0, 18))

    def test_capture(self):
        b = Board(9)
        b.play(1, 1, BLACK)
        b.play(0, 1, WHITE)
        b.play(0, 2, BLACK)
        b.play(5, 5, WHITE)
        # White at (0,1) has its last liberty at (0,0)
        self.assertTrue(b.play(0, 0, BLACK))
        self.assertEqual(int(b.grid[1, 0]), 0)
        self.assertEqual(b.captures[BLACK], 1)

    def test_suicide_is_illegal(self):
        b = Board(9)
        for x, y in [(0, 1), (1, 0), (1, 2)]:
            b.play(x, y, WHITE)
        self.assertFalse(b.is_legal(0, 0, BLACK))
        self.assertFalse(b.play(0, 0, BLACK))

    def test_ko_recapture_forbidden(self):
        b = Board(9)
        # Classic ko: white (2,3) has one liberty at (2,2); black captures there
        for x, y, c in [
            (1, 3, BLACK), (1, 2, WHITE), (3, 3, BLACK), (3, 2, WHITE),
            (2, 4, BLACK), (2, 1, WHITE), (7, 7, BLACK), (2, 3, WHITE),
            (7, 8, BLACK), (7, 6, WHITE), (2, 2, BLACK),
        ]:
            self.assertTrue(b.play(x, y, c))
        self.assertEqual(b.ko, (2, 3))
        self.assertFalse(b.is_legal(2, 3, WHITE))
        b.play(6, 6, BLACK)  # ko threat elsewhere
        self.assertTrue(b.is_legal(2, 3, WHITE))

    def test_area_score(self):
        b = Board(9)
        b.play(1, 1, BLACK)
        b.play(7, 7, WHITE)
        black_score, white_score = b.area_score()
        self.assertGreaterEqual(black_score, 1)
        self.assertGreaterEqual(white_score, 1 + b.komi)


if __name__ == "__main__":
    unittest.main()
