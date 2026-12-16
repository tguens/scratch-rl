"""chunked_log_probs = full-logits log-probs (values and gradients)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.rl_utils import chunked_log_probs, get_log_probs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_vllm_trainer import tiny_model


class TestChunkedLogProbs(unittest.TestCase):
    def test_same_values_and_grads(self):
        model = tiny_model()
        tokens = torch.randint(0, 32, (3, 17))
        weights = torch.randn(3, 16)  # any loss on logp

        ref = get_log_probs(model(tokens[:, :-1]).logits.float(), tokens[:, 1:])
        (ref * weights).sum().backward()
        ref_grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()

        for chunk_size in (1, 7, 48, 1000):  # 48 = B * T: one chunk
            logp = chunked_log_probs(model, tokens, chunk_size=chunk_size)
            (logp * weights).sum().backward()
            torch.testing.assert_close(logp, ref)
            for p, g in zip(model.parameters(), ref_grads):
                torch.testing.assert_close(p.grad, g)
            model.zero_grad()

    def test_entropy(self):
        model = tiny_model()
        tokens = torch.randint(0, 32, (3, 17))
        logp_all = model(tokens[:, :-1]).logits.float().log_softmax(-1)
        ref = -(logp_all.exp() * logp_all).sum(-1)  # (B, T)
        for chunk_size in (7, 1000):
            _, entropy = chunked_log_probs(model, tokens, chunk_size=chunk_size, return_entropy=True)
            torch.testing.assert_close(entropy, ref.detach())


if __name__ == "__main__":
    unittest.main()
