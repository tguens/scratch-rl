"""clipped_tokens = the tokens with zero gradient in areal_loss; zero_variance_groups."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.rl_utils import areal_loss, clipped_tokens, zero_variance_groups  # noqa: E402


class TestDiagnostics(unittest.TestCase):
    def test_clipped_tokens_have_no_gradient(self):
        torch.manual_seed(0)
        behav = torch.randn(6, 20)
        pi = (behav + 0.5 * torch.randn(6, 20)).requires_grad_()  # naive: prox = behav
        advantages = torch.tensor([[1.0], [-1.0], [2.0], [-0.5], [0.3], [-2.0]])
        mask = torch.ones(6, 20, dtype=torch.bool)

        areal_loss(pi, behav, behav, advantages, 4.0, 0.2, 0.28, mask).backward()
        clipped = clipped_tokens(pi, behav, advantages, 0.2, 0.28)
        self.assertTrue(clipped.any() and (~clipped).any())
        self.assertTrue((pi.grad[clipped] == 0).all())
        self.assertTrue((pi.grad[~clipped] != 0).all())

    def test_decoupled_one_step_clips_nothing(self):
        pi = torch.randn(3, 10)
        self.assertFalse(clipped_tokens(pi, pi.detach(), torch.randn(3, 1), 0.2, 0.28).any())

    def test_zero_variance_groups(self):
        rewards = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0])  # G = 3
        self.assertEqual(zero_variance_groups(rewards, 3).tolist(), [True, True, False])


if __name__ == "__main__":
    unittest.main()
