"""utils/torch_server.py with Qwen2.5-0.5B-Instruct (fp32), vs HF's full forward (no cache).
Many threads call the server at once, as the sampler does. MPS when available, else CPU.
"""

import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.torch_server import MiniTorchServer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
QUESTIONS = ["What is 2 + 3?", "Name a prime number.", "Say hello.", "What is 7 * 6?"]
LONG = "Write a long story about a cat."


class TestTorchServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(MODEL)
        cls.hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE).eval()
        cls.server = MiniTorchServer.from_pretrained(MODEL, DEVICE, slots=6, L_max=256)
        cls.server.start()
        cls.prompts = [cls.chat(q) for q in QUESTIONS]

    @classmethod
    def chat(cls, question):
        return cls.tok.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def hf_log_probs(self, c):
        # Log-probs of every next token, from HF's full forward on prompt + completion
        ids = torch.tensor([c.prompt_token_ids + c.token_ids], device=DEVICE)
        with torch.no_grad():
            logits = self.hf(ids).logits[0, len(c.prompt_token_ids) - 1 : -1]
        return logits.log_softmax(dim=-1)

    def generate(self, params, prompts=None):
        # One call per prompt, from 4 threads (as the sampler)
        prompts = prompts or self.prompts
        with ThreadPoolExecutor(4) as pool:
            calls = pool.map(lambda p: self.server.generate_completions([p], params), prompts)
            return [c for comps in calls for c in comps]

    def test_greedy(self):
        # n = 2 greedy samples per prompt (8 sequences, 6 slots): tokens = HF argmax, stop at EOS
        comps = self.generate(dict(n=2, temperature=0.0, max_tokens=64))
        self.assertEqual(len(comps), 8)
        for c in comps:
            lp = self.hf_log_probs(c)
            self.assertEqual(c.token_ids, lp.argmax(dim=-1).tolist())
            self.assertEqual(c.finish_reason, "stop")  # short answers: EOS before 64 tokens
            self.assertEqual(c.token_ids[-1], self.tok.eos_token_id)
            self.assertEqual(c.text, self.tok.decode(c.token_ids, skip_special_tokens=True))
        print(f"greedy: 8/8 = HF argmax, e.g. {comps[0].text!r}")

    def test_sampling_logprobs(self):
        # Raw log-probs (before the temperature), as vLLM: = HF's log-softmax, at any T
        for temperature in (1.0, 0.7):
            params = dict(n=2, temperature=temperature, max_tokens=32, top_k=-1, top_p=1.0)
            worst = 0.0
            for c in self.generate(params):
                ids = torch.tensor(c.token_ids, device=DEVICE)[:, None]
                ref = self.hf_log_probs(c).gather(1, ids)[:, 0]
                diff = (torch.tensor(c.logprobs, device=DEVICE) - ref).abs().max().item()
                worst = max(worst, diff)
            print(f"sampling T={temperature}: logprobs max diff vs HF {worst:.2e}")
            self.assertLess(worst, 1e-2)

    def test_seed(self):
        # The same seed: the same samples, alone or next to other requests (one generator per
        # sequence). n = 2: seed and seed + 1, so the two samples differ.
        params = dict(n=2, temperature=1.0, max_tokens=24, seed=7)
        a = self.server.generate_completions([self.prompts[1]], params)
        others = dict(n=3, temperature=1.0, max_tokens=24)
        with ThreadPoolExecutor(3) as pool:
            noise = [pool.submit(self.server.generate_completions, [p], others) for p in self.prompts]
            b = pool.submit(self.server.generate_completions, [self.prompts[1]], params).result()
            [f.result() for f in noise]
        self.assertEqual([c.token_ids for c in a], [c.token_ids for c in b])
        self.assertNotEqual(a[0].token_ids, a[1].token_ids)

    def test_eos_ids(self):
        # The tokenizer's EOS + generation_config's (as vLLM)
        self.assertEqual(self.server.eos_token_ids, [self.tok.eos_token_id, 151643])

    def test_stop_string(self):
        # Stop on a string from the middle of the greedy answer: cut right after it
        params = dict(n=1, temperature=0.0, max_tokens=64)
        full = self.server.generate_completions([self.prompts[2]], params)[0]
        stop = self.tok.decode(full.token_ids[3:5])
        c = self.server.generate_completions([self.prompts[2]], dict(params, stop=[stop]))[0]
        print(f"stop string {stop!r}: {c.text!r}")
        self.assertEqual(c.finish_reason, "stop")
        self.assertEqual(c.token_ids, full.token_ids[: len(c.token_ids)])
        self.assertIn(stop, self.tok.decode(c.token_ids))
        self.assertNotIn(stop, self.tok.decode(c.token_ids[:-1]))
        # The text ends at the stop string: before it, or after it with include_stop_str_in_output
        self.assertEqual(c.text, full.text[: full.text.find(stop)])
        params = dict(params, stop=[stop], include_stop_str_in_output=True)
        c = self.server.generate_completions([self.prompts[2]], params)[0]
        self.assertEqual(c.text, full.text[: full.text.find(stop) + len(stop)])

    def test_one_call_many_prompts(self):
        # One call, 3 prompts, n = 2: 6 completions in vLLM order (prompt 0's samples first)
        comps = self.server.generate_completions(
            self.prompts[:3], dict(n=2, temperature=0.0, max_tokens=16)
        )
        self.assertEqual(len(comps), 6)
        for k, c in enumerate(comps):
            self.assertEqual(c.prompt_token_ids, self.tok.encode(self.prompts[k // 2]))
        for a, b in zip(comps[0::2], comps[1::2]):  # greedy: the 2 samples are equal
            self.assertEqual(a.token_ids, b.token_ids)

    def test_abort(self):
        # 4 long calls: 3 groups in the 6 slots, 1 in the queue. Abort: all return "abort",
        # the queued one with no tokens. Then the server still works.
        # Greedy: a long story, no early EOS (at temperature 1, a sample can stop before the abort)
        params = dict(n=2, temperature=0.0, max_tokens=200)
        with ThreadPoolExecutor(4) as pool:
            futures = [
                pool.submit(self.server.generate_completions, [self.chat(LONG)], params)
                for _ in range(4)
            ]
            time.sleep(1.0)
            self.server.abort()
            comps = [c for f in futures for c in f.result()]

        print(f"abort: {sorted(len(c.token_ids) for c in comps)} tokens")
        self.assertEqual([c.finish_reason for c in comps], ["abort"] * 8)
        self.assertEqual(sum(len(c.token_ids) == 0 for c in comps), 2)  # the queued group

        c = self.server.generate_completions([self.prompts[0]], dict(temperature=0.0))[0]
        self.assertNotEqual(c.finish_reason, "abort")

    def test_rejected(self):
        # A bad request: its caller gets the error, the server goes on
        bad = [
            dict(n=0),
            dict(temperature=None),
            dict(top_p=0.8),  # not implemented
        ]
        for params in bad:
            with self.assertRaises((ValueError, TypeError)):
                self.server.generate_completions([self.prompts[0]], params)
        for prompt in ["", "hello " * 300, 123]:  # empty, longer than L_max, not a string
            with self.assertRaises(Exception):
                self.server.generate_completions([prompt], dict(n=1))

        c = self.server.generate_completions([self.prompts[0]], dict(temperature=0.0))[0]
        self.assertNotEqual(c.finish_reason, "abort")

    def test_str_prompt(self):
        # As vLLM: one string = one prompt (not one prompt per character)
        comps = self.server.generate_completions(self.prompts[0], dict(n=2, max_tokens=4))
        self.assertEqual(len(comps), 2)

    def test_L_max(self):
        # prompt + response stops at L_max, as vLLM's max_model_len
        n_prompt = len(self.tok.encode(self.chat(LONG)))
        server = MiniTorchServer(self.server.model, self.tok, slots=2, L_max=n_prompt + 3)
        server.start()
        c = server.generate_completions([self.chat(LONG)], dict(temperature=0.0, max_tokens=100))[0]
        server.stop()
        self.assertEqual((len(c.token_ids), c.finish_reason), (3, "length"))

    def test_start_stop(self):
        server = MiniTorchServer(self.server.model, self.tok, slots=2, L_max=512)
        with self.assertRaises(RuntimeError):  # not started
            server.generate_completions([self.prompts[0]], dict())

        # stop(): the calls in flight return with "abort"; later calls raise
        server.start()
        with ThreadPoolExecutor(1) as pool:
            params = dict(temperature=0.0, max_tokens=300)  # greedy: no early EOS
            future = pool.submit(server.generate_completions, [self.chat(LONG)], params)
            time.sleep(1.0)
            server.stop()
            self.assertEqual(future.result()[0].finish_reason, "abort")
        with self.assertRaises(RuntimeError):
            server.generate_completions([self.prompts[0]], dict())

    def test_recompute_on_update(self):
        # Greedy; new weights during the generation (last MLP zeroed). Recompute: the kv cache
        # is rebuilt, so the tokens after the update = the argmax of the new model (full forward)
        server = MiniTorchServer.from_pretrained(
            MODEL, DEVICE, slots=2, L_max=512, recompute_kv_on_update=True
        )
        server.start()
        new_weights = {k: v.clone() for k, v in server.model.state_dict().items()}
        new_weights["model.layers.23.mlp.down_proj.weight"].zero_()

        with ThreadPoolExecutor(1) as pool:
            params = dict(n=1, temperature=0.0, max_tokens=300)
            future = pool.submit(server.generate_completions, [self.chat(LONG)], params)
            time.sleep(2.0)
            server.update_weights(new_weights)
            c = future.result()[0]
        server.stop()

        a = self.hf_log_probs(c).argmax(dim=-1).tolist()
        layer = self.hf.model.layers[23].mlp.down_proj
        old = layer.weight.data.clone()
        layer.weight.data.zero_()
        b = self.hf_log_probs(c).argmax(dim=-1).tolist()
        layer.weight.data.copy_(old)

        toks = c.token_ids
        k = next(i for i in range(len(toks) + 1) if i == len(toks) or toks[i] != a[i])
        print(f"recompute: update at token {k} of {len(toks)}")
        self.assertTrue(0 < k < len(toks), "the update did not land during the generation")
        self.assertEqual(toks[k:], b[k:])

    def test_wait_on_update(self):
        # Greedy; new weights during the generation. Wait: the request in flight finishes on
        # the old weights (all tokens = the old model's argmax), then the weights load.
        server = MiniTorchServer.from_pretrained(
            MODEL, DEVICE, slots=2, L_max=512, wait_on_update=True
        )
        server.start()
        new_weights = {k: v.clone() for k, v in server.model.state_dict().items()}
        new_weights["model.layers.23.mlp.down_proj.weight"].zero_()

        with ThreadPoolExecutor(1) as pool:
            params = dict(n=1, temperature=0.0, max_tokens=300)
            future = pool.submit(server.generate_completions, [self.chat(LONG)], params)
            time.sleep(2.0)
            self.assertFalse(future.done(), "the request finished before the update")
            server.update_weights(new_weights)  # returns once loaded
            self.assertTrue(future.done())
            c = future.result()[0]
        loaded = server.model.model.layers[23].mlp.down_proj.weight
        self.assertEqual(loaded.abs().sum().item(), 0.0)
        server.stop()
        self.assertEqual(c.token_ids, self.hf_log_probs(c).argmax(dim=-1).tolist())

    @unittest.skipUnless(DEVICE == "mps", "bf16 on MPS")
    def test_bf16(self):
        # bf16 server (the sampler's default on MPS) vs HF fp32: log-probs close, not equal
        server = MiniTorchServer.from_pretrained(MODEL, DEVICE, torch.bfloat16, slots=4, L_max=256)
        server.start()
        comps = server.generate_completions(self.prompts, dict(n=1, temperature=1.0, max_tokens=32))
        server.stop()
        diffs = []
        for c in comps:
            ref = self.hf_log_probs(c).gather(1, torch.tensor(c.token_ids, device=DEVICE)[:, None])
            diffs.append((torch.tensor(c.logprobs, device=DEVICE) - ref[:, 0]).abs())
        diffs = torch.cat(diffs)
        print(f"bf16 vs HF fp32: logprobs mean diff {diffs.mean():.3f}, max {diffs.max():.2f}")
        self.assertLess(diffs.mean().item(), 0.1)

    def test_unsupported_params(self):
        with self.assertRaises(ValueError):
            self.server.generate_completions([self.prompts[0]], dict(top_p=0.8))


if __name__ == "__main__":
    unittest.main()
