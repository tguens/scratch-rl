"""utils/model.py vs HF's Qwen2ForCausalLM (fp32): packed training forward + backward,
packed prefill into the kv cache (the server's _prefill) + decode, greedy tokens.
CPU, and MPS when available. The CUDA kernels (flash-attn) are not tested here: GPU box only.
"""

import sys
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.model import DecodeContext, Qwen2ForCausalLM, TrainingContext, pack  # noqa: E402
from utils.torch_server import MiniTorchServer  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"  # 2 layers, GQA 4 / 2
REAL = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def load(model_id, device):
    hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="sdpa")
    ours = Qwen2ForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    return hf.to(device).eval(), ours.to(device).eval()


def rand_seqs(lengths, vocab, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(vocab, (n,), generator=g).tolist() for n in lengths]


def training_forward(model, seqs, device):
    input_ids, positions, cu_seqlens, max_seqlen = pack(seqs, device)
    return model(input_ids, positions, TrainingContext(cu_seqlens, max_seqlen))


def engine(model, slots, L_max):
    # The server's prefill (not started: no engine thread, no tokenizer needed)
    return MiniTorchServer(model, None, slots, L_max, eos_token_ids=[-1])


def decode(model, kv_cache, toks, slots, device):
    # One new token per slot (as the server's decode step) -> logits (B, V)
    slots = torch.tensor(slots, dtype=torch.int32, device=device)
    seqlens = kv_cache.seqlens[slots]
    ctx = DecodeContext(kv_cache, seqlens, slots)
    logits = model(torch.tensor(toks, device=device)[:, None], seqlens[:, None], ctx)[:, -1]
    kv_cache.seqlens[slots] += 1
    return logits


class TestQwenModel(unittest.TestCase):
    def check_forward(self, model_id, device, atol):
        hf, ours = load(model_id, device)
        seqs = rand_seqs((13, 5, 21), hf.config.vocab_size)
        with torch.no_grad():
            ref = [hf(torch.tensor([s], device=device)).logits[0] for s in seqs]

            # Training: one packed forward for the 3 sequences, no padding
            logits = training_forward(ours, seqs, device)
            err = (logits - torch.cat(ref)).abs().max().item()
            print(f"{model_id} {device} packed: max diff {err:.2e}")
            self.assertLess(err, atol)

            # Prefill (lengths 3, 4, 5): sequence 0 written to 2 slots (a group)
            server = engine(ours, slots=6, L_max=32)
            heads = [s[: 3 + i] for i, s in enumerate(seqs)]
            last = server._prefill(heads, [[5, 3], [1], [0]])  # (3, V)
            err = max((last[i] - ref[i][len(h) - 1]).abs().max().item() for i, h in enumerate(heads))

            # Decode: one step in the 4 slots, then sequences 0 and 2 go on (different lengths)
            rows = [(0, 5), (0, 3), (1, 1), (2, 0)]  # (sequence, slot)
            toks = [seqs[i][len(heads[i])] for i, _ in rows]
            step = decode(ours, server.kv_cache, toks, [s for _, s in rows], device)
            for r, (i, _) in enumerate(rows):
                err = max(err, (step[r] - ref[i][len(heads[i])]).abs().max().item())
            for t in range(4, 13):
                step = decode(ours, server.kv_cache, [seqs[0][t], seqs[2][t + 2]], [5, 0], device)
                err = max(err, (step[0] - ref[0][t]).abs().max().item(), (step[1] - ref[2][t + 2]).abs().max().item())
            print(f"{model_id} {device} prefill + decode: max diff {err:.2e}")
            self.assertLess(err, atol)

    def test_tiny_forward(self):
        for device in DEVICES:
            self.check_forward(TINY, device, atol=1e-5)

    def test_tiny_backward(self):
        # Packed loss: the same gradients as HF on the separate sequences
        for device in DEVICES:
            hf, ours = load(TINY, device)
            seqs = rand_seqs((9, 4, 15), hf.config.vocab_size, seed=1)

            loss_hf = sum(hf(torch.tensor([s], device=device)).logits.logsumexp(-1).sum() for s in seqs)
            loss_hf.backward()
            training_forward(ours, seqs, device).logsumexp(-1).sum().backward()

            grads = dict(hf.named_parameters())
            err = max((p.grad - grads[n].grad).abs().max().item() for n, p in ours.named_parameters())
            print(f"tiny {device} backward: max grad diff {err:.2e}")
            self.assertLess(err, 1e-4)

    def test_real_forward(self):
        # 24 layers: fp32 rounding differs between the two attention paths (logits ~ 10)
        for device in DEVICES:
            self.check_forward(REAL, device, atol=5e-3)

    def test_real_greedy(self):
        # 32 greedy tokens: prefill + decode with our cache = argmax of HF's full forward.
        # NOTE: not hf.generate: Qwen's generation_config adds repetition_penalty=1.1
        device = DEVICES[-1]
        hf, ours = load(REAL, device)
        prompt = rand_seqs((12,), 1000, seed=2)[0]
        with torch.no_grad():
            ref = list(prompt)
            for _ in range(32):
                ref.append(hf(torch.tensor([ref], device=device)).logits[0, -1].argmax().item())
            ref = ref[12:]

            server = engine(ours, slots=1, L_max=64)
            toks = [server._prefill([prompt], [[0]])[0].argmax().item()]
            for _ in range(31):
                toks.append(decode(ours, server.kv_cache, [toks[-1]], [0], device)[0].argmax().item())
        print(f"real {device} greedy: {sum(a == b for a, b in zip(toks, ref))}/32 tokens equal")
        self.assertEqual(toks, ref)


if __name__ == "__main__":
    unittest.main()
