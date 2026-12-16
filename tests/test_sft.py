"""src/main_sft.py: trace choice, decontamination, packing, steps, and the loss of a
packed step = the token-mean NLL of its samples computed one by one (CPU, tiny Qwen3)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main_sft as sft
from transformers import AutoModelForCausalLM, Qwen3Config
from utils.rl_utils import chunked_log_probs


def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, max_position_embeddings=128)  # fmt: skip
    return AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.float32)


def seqs(lengths, n_prompt=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(0, 64, (n,), generator=g).tolist(), n_prompt) for n in lengths]


class TestData(unittest.TestCase):
    def test_best_trace(self):
        row = {
            "generations": ["<think>\nlong long</think> \\boxed{1}", "<think>\nx</think> \\boxed{1}",
                            "<think>\ny</think> \\boxed{2}", "<think>\nz \\boxed{1}"],
            "correctness_math_verify": [True, True, False, True],
            "is_reasoning_complete": [True, True, True, True],
        }  # fmt: skip
        self.assertEqual(sft.best_trace(row), "<think>\nx</think> \\boxed{1}")
        row["correctness_math_verify"] = [False, False, True, True]  # 4th: no </think>
        row["generations"][2] = "<think>\ny</think> no box"
        self.assertIsNone(sft.best_trace(row))

    def test_decontaminate(self):
        bench = ["Find the number of ordered pairs $(a,b)$ of integers such that $a^2 + b^2 = 25$.",
                 "Compute $1+1$."]  # fmt: skip
        dc = sft.Decontaminator(bench, n=8)
        self.assertTrue(dc("Problem 3. Find the number of ordered pairs (a, b) of integers such that a^2+b^2=25."))
        self.assertTrue(dc("compute  $1 + 1$ ."))  # short problem: in order
        self.assertFalse(dc("Find the number of ordered triples of reals with x+y+z=1."))


class TestPacking(unittest.TestCase):
    def test_pack(self):
        mb = sft.pack(seqs([5, 4]))
        self.assertEqual(mb.positions.tolist(), [[0, 1, 2, 3, 4, 0, 1, 2, 3]])
        # targets: tokens 1..8; response tokens = 3, 4 (sample 0) and 8 (sample 1)
        self.assertEqual(mb.mask.tolist(), [[False, False, True, True, False, False, False, True]])
        self.assertEqual(mb.n_tokens, 3)

    def test_steps_cover_each_sample_once(self):
        lengths = [5, 9, 3, 12, 7, 6, 8, 4, 10, 11]
        conf = sft.SFTConf(microbatch_tokens=16, batch_tokens=30)
        for epoch in range(2):
            steps = sft.make_steps(seqs(lengths), conf, epoch)
            mbs = [mb for step in steps for mb in step]
            self.assertTrue(all(mb.tokens.numel() <= 16 for mb in mbs))
            self.assertEqual(sum(mb.tokens.numel() for mb in mbs), sum(lengths))
            self.assertEqual(sum(mb.positions.eq(0).sum().item() for mb in mbs), len(lengths))
            self.assertTrue(all(sum(mb.tokens.numel() for mb in s) < 30 + 16 for s in steps))


class TestTrainStep(unittest.TestCase):
    def test_packed_loss_equals_per_sample(self):
        model = tiny_model()
        data = seqs([10, 7, 12, 5], seed=1)
        conf = sft.SFTConf(microbatch_tokens=20, batch_tokens=1000, lr=0.0)
        (step,) = sft.make_steps(data, conf, 0)
        self.assertGreater(len(step), 1)  # several microbatches in the step
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        loss = sft.train_step(model, optimizer, step, conf)["loss"]

        nll, n = 0.0, 0
        with torch.no_grad():
            for ids, n_prompt in data:
                logp = chunked_log_probs(model, torch.tensor([ids]))[0]
                nll -= logp[n_prompt - 1 :].sum().item()
                n += len(ids) - n_prompt
        self.assertAlmostEqual(loss, nll / n, places=4)

    def test_loss_goes_down(self):
        model = tiny_model()
        data = seqs([10, 12], seed=2)
        conf = sft.SFTConf(microbatch_tokens=32, batch_tokens=1000)
        (step,) = sft.make_steps(data, conf, 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        losses = [sft.train_step(model, optimizer, step, conf)["loss"] for _ in range(20)]
        self.assertLess(losses[-1], 0.5 * losses[0])

    def test_lr_schedule(self):
        conf = sft.SFTConf(lr=1e-5, warmup_frac=0.1, min_lr_frac=0.1)
        lrs = [sft.lr_at(i, 100, conf) for i in range(100)]
        self.assertAlmostEqual(lrs[9], 1e-5)
        self.assertTrue(all(a <= b for a, b in zip(lrs[:10], lrs[1:10])))
        self.assertGreater(lrs[-1], 1e-6)
        self.assertLess(lrs[-1], 1.1e-6)



class TestCheckpoints(unittest.TestCase):
    """train() end to end on CPU (tiny Qwen3, real tokenizer): checkpoints, latest, run.json,
    metrics mirror; a crash at step 3 + --resume gives the same weights as no crash."""

    def setUp(self):
        import json
        import tempfile

        from transformers import AutoTokenizer

        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
        model = tiny_model_vocab(len(tokenizer))
        model.save_pretrained(d / "model")
        tokenizer.save_pretrained(d / "model")
        rows = [dict(prompt=sft.make_prompt(tokenizer, f"What is {i} + {i}?"),
                     response=f"{i} plus {i}.</think> \\boxed{{{2 * i}}}<|im_end|>") for i in range(24)]  # fmt: skip
        (d / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.conf = dict(model_id=str(d / "model"), data_path=str(d / "data.jsonl"), n_samples=0,
                         epochs=2, lr=1e-3, batch_tokens=300, microbatch_tokens=200, save_every=2,
                         save_dir=str(d / "out"), resume_dir=str(d / "resume"), wandb_project=None)  # fmt: skip
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def weights(self, name):
        out = self.d / "out" / name
        latest = (out / "latest").read_text().strip()
        model = AutoModelForCausalLM.from_pretrained(out / latest, dtype=torch.float32)
        return latest, model.state_dict()

    def test_resume_matches(self):
        from unittest.mock import patch

        sft.train(sft.SFTConf(name="a", **self.conf))
        latest, a = self.weights("a")
        out = self.d / "out" / "a"
        steps = sorted(p.name for p in out.iterdir() if p.name.startswith("step_"))
        self.assertGreaterEqual(len(steps), 3)
        self.assertEqual(latest, steps[-1])
        self.assertTrue((out / "run.json").exists() and (out / "metrics.jsonl").exists())
        self.assertFalse(any(p.name.endswith(".tmp") for p in out.iterdir()))

        real, calls = sft.train_step, []

        def crash_at_3(*args):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("crash")
            return real(*args)

        with patch.object(sft, "train_step", crash_at_3), self.assertRaises(RuntimeError):
            sft.train(sft.SFTConf(name="b", **self.conf))
        with self.assertRaises(SystemExit):  # checkpoints exist: no silent overwrite
            sft.train(sft.SFTConf(name="b", **self.conf))
        sft.train(sft.SFTConf(name="b", resume=1, **self.conf))
        latest_b, b = self.weights("b")
        self.assertEqual(latest_b, latest)
        for k in a:  # bf16 checkpoints of the same fp32 weights
            self.assertTrue(torch.equal(a[k], b[k]), k)


def tiny_model_vocab(vocab):
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=vocab, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, max_position_embeddings=512, tie_word_embeddings=True)  # fmt: skip
    return AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.float32)

if __name__ == "__main__":
    unittest.main()
