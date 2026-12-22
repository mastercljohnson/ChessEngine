import unittest

import torch

from ml.core.encoding import encode_bitboards
from ml.core.model import BitboardMLP


class BitboardMLPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = BitboardMLP(output_channels=3).eval()
        self.planes = encode_bitboards([1 << 8] + [0] * 11)

    def test_single_position_keeps_batch_dimension(self):
        with torch.inference_mode():
            scores = self.model(self.planes)

        self.assertEqual(scores.shape, (1, 3, 8, 8))
        self.assertTrue(torch.isfinite(scores).all().item())

    def test_batch_matches_individual_predictions(self):
        other = encode_bitboards([0] * 11 + [1 << 63])
        with torch.inference_mode():
            scores = self.model(torch.stack((self.planes, other)))
            individual = torch.cat((self.model(self.planes), self.model(other)))

        self.assertEqual(scores.shape, (2, 3, 8, 8))
        self.assertTrue(torch.isfinite(scores).all().item())
        torch.testing.assert_close(scores, individual)

    def test_output_channels_and_hidden_sizes_are_configurable(self):
        model = BitboardMLP(output_channels=1, hidden_sizes=(32,))
        with torch.inference_mode():
            self.assertEqual(model(self.planes).shape, (1, 1, 8, 8))

    def test_wrong_input_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(torch.zeros(8, 8, 12))


if __name__ == "__main__":
    unittest.main()
