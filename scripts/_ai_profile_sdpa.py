"""Why is the fp32 train step slower on MPS than on CPU? Time the pieces of one microbatch.

1. sdpa alone, Qwen2.5-0.5B shapes (14 heads, head dim 64, N tokens): no mask + is_causal
   (one sequence), a block-diagonal causal mask (packed: what HF builds from position_ids),
   fp32 / bf16, forward and forward + backward.
2. The model's matmuls: MLP (N x 896 x 4864) and the LM head (N x 896 x 151936).
3. The whole model, forward + backward: one packed row vs the same tokens as separate rows.

  python scripts/_ai_profile_sdpa.py [--n 1024] [--devices mps cpu]
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trainer import get_model_and_tokenizer
from utils.rl_utils import chunked_log_probs

H, D, HIDDEN, MLP, VOCAB = 14, 64, 896, 4864, 151936
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def timed(fn, device, warmup=2, iters=5):
    """Mean seconds per call."""
    for _ in range(warmup):
        fn()
    sync(device)
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - t) / iters


def block_causal_mask(n, seq_len, device):
    """Packed row of n tokens = sequences of seq_len: True = attend (same sequence, causal)."""
    seq = torch.arange(n, device=device) // seq_len
    causal = torch.ones(n, n, dtype=torch.bool, device=device).tril()
    return (causal & (seq[:, None] == seq[None, :]))[None, None]


def bench_sdpa(n, device, dtype, seq_len):
    q, k, v = (torch.randn(1, H, n, D, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    mask = block_causal_mask(n, seq_len, device)
    flops = 4 * H * n * n * D  # QK^T + PV, dense (the kernel does not skip masked blocks)
    for name, kw in (("is_causal", {"is_causal": True}), ("block mask", {"attn_mask": mask})):
        fwd = timed(lambda kw=kw: F.scaled_dot_product_attention(q, k, v, **kw), device)
        both = timed(
            lambda kw=kw: F.scaled_dot_product_attention(q, k, v, **kw).sum().backward(), device
        )
        print(f"  sdpa {name:10s}: fwd {fwd * 1e3:7.1f} ms ({flops / fwd / 1e12:5.2f} TFLOP/s), "
              f"fwd+bwd {both * 1e3:7.1f} ms ({3 * flops / both / 1e12:5.2f} TFLOP/s)")


def bench_matmul(n, device, dtype):
    x = torch.randn(n, HIDDEN, device=device, dtype=dtype)
    for name, out in (("MLP up", MLP), ("LM head", VOCAB)):
        w = torch.randn(HIDDEN, out, device=device, dtype=dtype)
        s = timed(lambda w=w: x @ w, device)
        print(f"  matmul {name:8s}: {s * 1e3:7.1f} ms ({2 * n * HIDDEN * out / s / 1e12:5.2f} TFLOP/s)")


def bench_model(n, device, seq_len):
    """fp32, no autocast (the planned default on CPU / MPS)."""
    model, _ = get_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", device=device)
    k = n // seq_len
    tokens = torch.randint(100, 20000, (k, seq_len), device=device)
    positions = torch.arange(seq_len, device=device).repeat(k, 1)
    layouts = {
        "packed (1 row, block mask)": (tokens.reshape(1, n), positions.reshape(1, n)),
        f"rows ({k} x {seq_len}, is_causal)": (tokens, positions),
    }
    for name, (t, p) in layouts.items():
        s = timed(
            lambda t=t, p=p: chunked_log_probs(model, t, p).sum().backward(),
            device,
            warmup=1,
            iters=3,
        )
        print(f"  model fwd+bwd {name}: {s:6.2f} s ({6 * 494e6 * n / s / 1e12:5.2f} TFLOP/s on 6PN)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1024)  # tokens per microbatch
    parser.add_argument("--seq-len", type=int, default=256)  # tokens per packed sequence
    parser.add_argument("--devices", nargs="+", default=["mps", "cpu"])
    args = parser.parse_args()
    print(f"torch {torch.__version__}, N={args.n}, sequences of {args.seq_len}")
    for device in args.devices:
        for dname, dtype in DTYPES.items():
            print(f"{device} {dname}")
            bench_sdpa(args.n, device, dtype, args.seq_len)
            bench_matmul(args.n, device, dtype)
        print(f"{device} fp32 model")
        bench_model(args.n, device, args.seq_len)
