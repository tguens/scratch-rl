"""trainer.py: packing, microbatching, the losses, and learning on a tiny model (CPU)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sampler import Sample
from trainer import (
    LOSSES,
    EvalMetrics,
    MetricsLogger,
    Trainer,
    TrainerConf,
    TrainMetrics,
    _pack,
)
from utils.rl_utils import chunked_log_probs, get_log_probs, gspo_loss

torch.set_num_threads(4)  # 128 cores: thread overhead >> work on a tiny model
G = 4
ALL = 10_000  # microbatch_tokens: all the samples of a minibatch in one microbatch


def make_trainer(model, microbatch_tokens=ALL, n_minibatches=1, **kw):
    """A Trainer without queue nor weight sync. kw: TrainerConf fields."""
    conf = TrainerConf(
        group_size=G, batch_groups=2, max_ahead=0, max_tokens=100,
        microbatch_tokens=microbatch_tokens, n_minibatches=n_minibatches, **kw,
    )
    logger = MetricsLogger(os.devnull, {})
    return Trainer(conf, model, None, logger, None, None)  # type: ignore[arg-type]


def train_step(model, optimizer, samples, microbatch_tokens=ALL, n_minibatches=1, **kw):
    """Trainer._train_step on its own."""
    trainer = make_trainer(model, microbatch_tokens, n_minibatches, **kw)
    trainer.optimizer = optimizer
    try:
        return trainer._train_step(samples)
    finally:
        trainer.close()


def tiny_model(seed=0):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(config).float()


def own_logprobs(model, prompt, response):
    """Rollout log-probs as vLLM would give them: one unpadded sequence."""
    tokens = torch.tensor([prompt + response], device=next(model.parameters()).device)
    with torch.no_grad():
        logits = model(tokens[:, :-1]).logits.float()
    return get_log_probs(logits, tokens[:, 1:])[0, len(prompt) - 1 :].tolist()


def make_samples(model, n_groups=2, seed=0):
    """Groups of G responses with different lengths; rewards 1, 0, 1, 0 per group."""
    g = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(n_groups):
        prompt = torch.randint(1, 32, (int(torch.randint(3, 6, (1,), generator=g)),), generator=g).tolist()
        for j in range(G):
            n = int(torch.randint(2, 7, (1,), generator=g))
            response = torch.randint(1, 32, (n,), generator=g).tolist()
            samples.append(
                Sample(
                    prompt_ids=prompt,
                    token_ids=response,
                    logprobs=own_logprobs(model, prompt, response),
                    reward=float(j % 2 == 0),
                    updates_spanned=0,
                    grade_s=0.0,
                )
            )
    return samples


def seq_logp(model, samples):
    return torch.tensor([sum(own_logprobs(model, s.prompt_ids, s.token_ids)) for s in samples])


class TestVLLMTrainer(unittest.TestCase):
    def test_pack_alignment(self):
        # Packed samples (one row, positions restart at 0): HF attends within each sample
        # only, so the per-token log-probs = one forward per sample (= behav, on-policy).
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for device in devices:
            model = tiny_model().to(device)
            samples = make_samples(model)
            mb = _pack(samples, [1.0] * len(samples), 0, torch.device(device))
            self.assertEqual(mb.mask.sum().item(), mb.n_tokens)
            self.assertEqual(mb.n_tokens, sum(len(s.token_ids) for s in samples))
            with torch.no_grad():
                logp = chunked_log_probs(model, mb.tokens, mb.positions)
            diff = (logp - mb.behav_logp)[mb.mask].abs().max().item()
            self.assertLess(diff, 1e-5, device)

    def test_pack_microbatches(self):
        # Budget 15 tokens, 2 minibatches: no microbatch spans two minibatches, each within
        # the budget unless it holds one sample (a longer one).
        model = tiny_model()
        samples = make_samples(model)
        samples[1].token_ids = samples[1].token_ids * 4  # longer than the budget
        samples[1].logprobs = samples[1].logprobs * 4
        trainer = make_trainer(model, microbatch_tokens=15, n_minibatches=2)
        mbs = trainer._pack_microbatches(samples, [1.0] * len(samples), torch.device("cpu"))
        trainer.close()
        self.assertEqual(sum(mb.n_seqs for mb in mbs), len(samples))
        self.assertEqual([mb.minibatch for mb in mbs], sorted(mb.minibatch for mb in mbs))
        self.assertEqual(sum(mb.n_seqs for mb in mbs if mb.minibatch == 0), G)
        for mb in mbs:
            self.assertTrue(mb.tokens.shape[1] <= 15 or mb.n_seqs == 1)
        self.assertTrue(any(mb.n_seqs == 1 and mb.tokens.shape[1] > 15 for mb in mbs))

    def test_logp_diff_zero_on_policy(self):
        model = tiny_model()
        samples = make_samples(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        out = train_step(model, opt, samples, microbatch_tokens=20)
        self.assertLess(out["log_w"].abs().max().item(), 1e-5)

    def test_metrics_on_policy(self):
        # TrainMetrics from the raw outputs: on-policy -> logp_diff 0, ESS 1
        model = tiny_model()
        samples = make_samples(model)
        out = train_step(model, torch.optim.SGD(model.parameters(), lr=0.0), samples)
        m = TrainMetrics(
            **out, max_tokens=4, group_size=G, step=0, time=0.0, staleness=[0], updates_spanned=[0],
            grade_s=[0.0], n_dropped=0, n_filtered=0, tok_per_s=0.0,
            wait_s=0.0, train_s=0.0, sync_s=0.0,
        )
        self.assertFalse(m.skipped)
        self.assertLess(m.logp_diff, 1e-5)
        self.assertAlmostEqual(m.ess, 1.0, places=5)
        self.assertGreater(m.entropy, 0.0)
        self.assertEqual(m.zero_std_frac, 0.0)  # rewards 1, 0, 1, 0 per group
        self.assertEqual(m.reward, 0.5)
        self.assertEqual(m.truncated, sum(n >= 4 for n in m.lengths) / len(m.lengths))
        self.assertIn("TRAINER step 0", str(m))

    def test_logger(self):
        # JSONL: conf line + one line per record. wandb (stub): scalars, histograms, a table.
        model = tiny_model()
        out = train_step(model, torch.optim.SGD(model.parameters(), lr=0.0), make_samples(model))
        m = TrainMetrics(
            **out, max_tokens=4, group_size=G, step=1, time=0.0, staleness=[0, 1], updates_spanned=[0, 0],
            grade_s=[0.0, 0.0], n_dropped=0, n_filtered=0, tok_per_s=0.0,
            wait_s=0.0, train_s=0.0, sync_s=0.0,
        )
        answers = [{"question": "q", "response": "r", "answer": "1", "reward": 1.0}]
        e = EvalMetrics(step=2, time=0.0, accuracy=0.5, format_rate=1.0, eval_s=0.1, answers=answers)
        calls = []
        stub = SimpleNamespace(
            init=lambda **kw: calls.append(("init", kw)),
            log=lambda data, step: calls.append(("log", data, step)),
            finish=lambda: calls.append(("finish",)),
            Table=lambda columns, data: ("table", columns, data),
            Histogram=lambda values: ("hist", values),
        )
        path = os.path.join(tempfile.mkdtemp(), "metrics_run.jsonl")
        with patch.dict(sys.modules, {"wandb": stub}):
            logger = MetricsLogger(path, {"lr": 1.0}, wandb_project="p")
            logger.log(m)
            logger.log(e)
            logger.close()
        with open(path) as f:
            types = [json.loads(line)["type"] for line in f]
        self.assertEqual(types, ["conf", "train", "eval"])
        self.assertEqual(calls[0], ("init", {"project": "p", "name": "metrics_run", "config": {"lr": 1.0}}))
        _, train, step = calls[1]
        self.assertEqual(step, 1)
        self.assertEqual(train["train/reward"], m.reward)
        self.assertEqual(train["train/staleness"], ("hist", [0, 1]))
        _, ev, step = calls[2]
        self.assertEqual((step, ev["eval/accuracy"]), (2, 0.5))
        self.assertEqual(ev["eval/answers"], ("table", ["question", "response", "answer", "reward"], [["q", "r", "1", 1.0]]))
        self.assertEqual(calls[3], ("finish",))

    def test_microbatch_invariance(self):
        # Weighted microbatches (tokens; gspo: sequences): the same gradient for any budget,
        # from one sample per microbatch (no packing) to all of them in one.
        for loss in LOSSES:
            grads = []
            for budget in (1, 20, ALL):
                model = tiny_model()
                samples = make_samples(model)
                opt = torch.optim.SGD(model.parameters(), lr=0.0)
                train_step(model, opt, samples, microbatch_tokens=budget, loss=loss)
                grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
            for g in grads[1:]:
                torch.testing.assert_close(g, grads[0], rtol=1e-4, atol=1e-6, msg=loss)

    def test_gspo_loss(self):
        # Two packed sequences (seq_ids). On-policy (pi = prox = behav): sequence ratio 1,
        # loss = -mean(A) over the sequences. A sequence ratio past the clip: no gradient.
        pi = torch.randn(1, 9, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 1, 1]]).bool()
        seq_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
        adv = torch.tensor([[1.0] * 4 + [-2.0] * 5])
        loss = gspo_loss(pi, pi.detach(), pi.detach(), adv, 4.0, 3e-4, 4e-4, mask, seq_ids, 2)
        torch.testing.assert_close(loss, torch.tensor(0.5))
        prox = pi.detach() - 0.01  # ratio e^0.01 > 1 + 4e-4: clipped for A > 0 (sequence 0)
        gspo_loss(pi, prox, prox, adv, 4.0, 3e-4, 4e-4, mask, seq_ids, 2).backward()
        self.assertEqual(pi.grad[0, :4].abs().sum().item(), 0.0)
        self.assertGreater(pi.grad[0, 4:].abs().sum().item(), 0.0)

    def test_minibatch_is_train_step_on_its_groups(self):
        # lr 0: the weights do not move, so the last minibatch's gradient = a train_step
        # on its groups alone; pi_prox = pi_theta, so the clip stops nothing.
        model = tiny_model()
        samples = make_samples(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        out = train_step(model, opt, samples, microbatch_tokens=20, n_minibatches=2)
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        model_b = tiny_model()
        train_step(model_b, torch.optim.SGD(model_b.parameters(), lr=0.0), samples[G:],
                   microbatch_tokens=20)
        torch.testing.assert_close(grad, torch.cat([p.grad.flatten() for p in model_b.parameters()]))
        self.assertFalse(out["clipped"].any())
        self.assertLess(out["log_w"].abs().max().item(), 1e-5)

    def test_one_step_per_minibatch(self):
        model = tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        train_step(model, opt, make_samples(model), microbatch_tokens=20, n_minibatches=2)
        self.assertTrue(all(s["step"] == 2 for s in opt.state.values()))

    def test_skip_without_reward_variation(self):
        model = tiny_model()
        samples = make_samples(model)
        for s in samples:
            s.reward = 1.0
        before = [p.detach().clone() for p in model.parameters()]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        out = train_step(model, opt, samples)
        self.assertIsNone(out["loss"])
        for b, p in zip(before, model.parameters()):
            self.assertTrue(torch.equal(b, p))

    def test_learns_rewarded_responses(self):
        # The direction of the update: rewarded responses more likely, others less. Each loss,
        # and the advantage without std (Dr. GRPO).
        for kw in [{"loss": loss} for loss in LOSSES] + [{"std_normalize": False}]:
            with self.subTest(**kw):
                model = tiny_model()
                samples = make_samples(model)
                good = torch.tensor([s.reward == 1.0 for s in samples])
                start = seq_logp(model, samples)
                opt = torch.optim.AdamW(
                    model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0
                )
                for _ in range(20):
                    for s in samples:  # stay on-policy: refresh the rollout log-probs
                        s.logprobs = own_logprobs(model, s.prompt_ids, s.token_ids)
                    train_step(model, opt, samples, **kw)
                delta = seq_logp(model, samples) - start
                self.assertTrue((delta[good] > 0).all(), delta)
                self.assertTrue((delta[~good] < 0).all(), delta)


if __name__ == "__main__":
    unittest.main()
