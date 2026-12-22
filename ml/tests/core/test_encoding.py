import unittest

import chess
import torch

from ml.core.encoding import PIECE_PLANES, encode_bitboards, encode_board


class EncodeBitboardsTests(unittest.TestCase):
    def test_piece_channels_and_square_orientation(self):
        # Pin the order to Rust's Piece::idx independently of the encoder.
        self.assertEqual(PIECE_PLANES, tuple("PNBRQKpnbrqk"))
        squares = (8, 1, 2, 0, 3, 4, 48, 57, 58, 63, 59, 60)
        planes = encode_bitboards([1 << square for square in squares])

        self.assertEqual(planes.shape, (12, 8, 8))
        self.assertEqual(planes.dtype, torch.float32)
        self.assertEqual(
            planes.nonzero().tolist(),
            [
                [0, 1, 0],   # White pawn a2
                [1, 0, 1],   # White knight b1
                [2, 0, 2],
                [3, 0, 0],   # White rook a1
                [4, 0, 3],
                [5, 0, 4],
                [6, 6, 0],   # Black pawn a7
                [7, 7, 1],
                [8, 7, 2],
                [9, 7, 7],   # Black rook h8, bit 63
                [10, 7, 3],
                [11, 7, 4],
            ],
        )
        self.assertTrue(((planes == 0) | (planes == 1)).all().item())

    def test_empty_and_full_planes(self):
        planes = encode_bitboards([(1 << 64) - 1] + [0] * 11)
        self.assertTrue((planes[0] == 1).all().item())
        self.assertTrue((planes[1:] == 0).all().item())

    def test_invalid_bitboards(self):
        for count in (11, 13):
            with self.subTest(count=count), self.assertRaises(ValueError):
                encode_bitboards([0] * count)
        for mask in (-1, 1 << 64):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                encode_bitboards([mask] + [0] * 11)
        with self.assertRaises(TypeError):
            encode_bitboards([1.5] + [0] * 11)


class EncodeBoardTests(unittest.TestCase):
    def test_board_uses_bitboard_plane_order(self):
        board = chess.Board()
        planes = encode_board(board)
        for plane, symbol in enumerate(PIECE_PLANES):
            piece = chess.Piece.from_symbol(symbol)
            expected = board.pieces_mask(piece.piece_type, piece.color)
            self.assertEqual(planes[plane].flatten().nonzero().flatten().tolist(), list(chess.scan_forward(expected)))


if __name__ == "__main__":
    unittest.main()
