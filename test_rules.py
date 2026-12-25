import unittest
import chess
from rules import state

class RulesTests(unittest.TestCase):
    def test_perspective_mirror(self):
        board = chess.Board()
        for m in ["e2e4", "d7d5", "e4d5", "g8f6"]:
            board.push_uci(m)
        a, b = state(board), state(board.mirror())
        self.assertEqual(a[a.index("(" ,1):], b[b.index("(",1):])
        self.assertTrue(a.startswith("(1 "))
        self.assertTrue(b.startswith("(-1 "))

    def test_en_passant(self):
        board = chess.Board()
        for m in ["e2e4", "a7a6", "e4e5", "d7d5"]:
            board.push_uci(m)
        self.assertIn("e5d6", [m.uci() for m in board.legal_moves])
        self.assertIn("775", state(board).replace(")", "").split())

    def test_castling(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertIn("e1g1", [m.uci() for m in board.legal_moves])
        self.assertIn("e1c1", [m.uci() for m in board.legal_moves])
        self.assertTrue(state(board).endswith("768 769 770 771))"))

    def test_promotion(self):
        board = chess.Board("7k/P7/8/8/8/8/8/1K6 w - - 0 1")
        self.assertEqual({m.uci() for m in board.legal_moves if m.promotion},
                         {"a7a8q","a7a8r","a7a8b","a7a8n"})

    def test_insufficient_material(self):
        board = chess.Board("8/8/8/8/8/8/k7/7K w - - 0 1")
        self.assertTrue(state(board).startswith("(1 0 "))

if __name__ == "__main__":
    unittest.main()
