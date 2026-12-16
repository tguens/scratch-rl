"""Named experiment presets and CLI runner: `python scripts/runs.py <run_name> [port]`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# Base GPU preset: 32 groups x 8 rollouts = 256 rollouts/step.
GPU = dict(
    n_steps=150,
    batch_groups=32,
    group_size=8,
    max_tokens=512,
    n_threads=64,
    microbatch_size=8,  # 16: fp32 logits (16 x T x 152k) near OOM on 80 GB
    eval_size=256,
    eval_every=10,
    wandb_project="scratch-rl",
)

# Baseline recipe: OLMo-2 1B base, r1_zero prompt, lr 3e-6 (1e-5 collapses with fp32 master weights).
OLMO = dict(
    GPU, model_id="allenai/OLMo-2-0425-1B", prompt="r1_zero", lr=3e-6, microbatch_size=4
)  # 1.5B params: microbatch 8 (~50 GB) OOMs next to vLLM

# MATH model: same recipe as OLMO with the boxed chat prompt (r1_zero never emits </answer> on base Qwen3).
QWEN3 = dict(OLMO, model_id="Qwen/Qwen3-1.7B-Base", prompt="question_only")

RUNS: dict[str, dict] = {
    # One vLLM server (port) per run so runs can share GPUs.
    "sync": dict(OLMO, sync_mode="wait", max_ahead=0, port=8000),
    "async": dict(OLMO, sync_mode="keep", max_ahead=1, port=8100),
    "sync_s2": dict(OLMO, sync_mode="wait", max_ahead=0, port=8000, seed=2027),
    "async_s2": dict(OLMO, sync_mode="keep", max_ahead=1, port=8100, seed=2027),
    "qwen_sync": dict(
        QWEN3,
        sync_mode="wait",
        max_ahead=0,
        port=8000,
        microbatch_size=2,
        vllm_util=0.25,
    ),
    "qwen_async": dict(QWEN3, sync_mode="keep", max_ahead=1, port=8100),
}

# ---- Set 1: Sync vs. Async & Staleness Sweep ----
# GSM8K: 100 steps, full test set (1,319 questions).
OLMO_N = dict(OLMO, n_steps=100, eval_size=1319, vllm_util=0.25)
# MATH: MATH500 eval, 1,024-token responses.
MATH = dict(
    QWEN3,
    dataset="math",
    n_steps=100,
    max_tokens=1024,
    eval_size=500,
    eval_every=20,
    microbatch_size=2,
    vllm_util=0.25,
)
for _seed in (2026, 2027, 2028):
    RUNS[f"sync_s{_seed}"] = dict(OLMO_N, sync_mode="wait", max_ahead=0, seed=_seed)
    RUNS[f"async1_s{_seed}"] = dict(OLMO_N, sync_mode="keep", max_ahead=1, seed=_seed)
for _eta in (2, 4, 8):
    RUNS[f"async{_eta}_s2026"] = dict(OLMO_N, sync_mode="keep", max_ahead=_eta)
    RUNS[f"async{_eta}_naive_s2026"] = dict(RUNS[f"async{_eta}_s2026"], decoupled=False)
for _seed in (2026, 2027):
    RUNS[f"math_sync_s{_seed}"] = dict(MATH, sync_mode="wait", max_ahead=0, seed=_seed)
    RUNS[f"math_async1_s{_seed}"] = dict(MATH, sync_mode="keep", max_ahead=1, seed=_seed)
RUNS["math_async4_s2026"] = dict(MATH, sync_mode="keep", max_ahead=4)
RUNS["math_async4_naive_s2026"] = dict(RUNS["math_async4_s2026"], decoupled=False)
RUNS["math_async4_s2027"] = dict(RUNS["math_async4_s2026"], seed=2027)
RUNS["math_async4_naive_s2027"] = dict(RUNS["math_async4_naive_s2026"], seed=2027)
RUNS["smoke_ess"] = dict(
    OLMO, sync_mode="keep", max_ahead=4, n_steps=8, eval_size=64, vllm_util=0.25
)

# ---- Set 2: MATH2K (2,048-token responses) Ablations ----
MATH2K = dict(MATH, max_tokens=2048, max_model_len=4096)
RUNS["smoke_math2k"] = dict(
    MATH2K, sync_mode="keep", max_ahead=1, n_steps=5, eval_size=64
)
ONE_RUN = dict(vllm_util=0.9, max_num_seqs=1024)
RUNS["smoke_one_run"] = dict(
    MATH2K,
    **ONE_RUN,
    sync_mode="keep",
    max_ahead=1,
    n_steps=3,
    eval_size=64,
    microbatch_size=4,
)
SET2 = dict(MATH2K, sync_mode="keep")
for _eta in (1, 2):
    RUNS[f"set2_eta{_eta}"] = dict(SET2, max_ahead=_eta)
RUNS["set2_eta1_s2027"] = dict(RUNS["set2_eta1"], seed=2027)
RUNS["set2_eta1_lr1e-6"] = dict(RUNS["set2_eta1"], lr=1e-6)
RUNS["set2_eta1_lr1e-5"] = dict(RUNS["set2_eta1"], lr=1e-5)
for _k in (2, 4):
    RUNS[f"set2_eta1_mb{_k}"] = dict(RUNS["set2_eta1"], n_minibatches=_k)
for _eta in (1, 2):
    RUNS[f"set2_eta{_eta}_filter"] = dict(RUNS[f"set2_eta{_eta}"], filter_groups=True)
RUNS["set2_eta2_micro1"] = dict(RUNS["set2_eta2"], microbatch_size=1)

# ---- Set 3: Global Batch-Size & Budget Scaling ----
# Fixed 3,200-group budget across batch sizes; evals aligned on prompts seen.
for _eta in (1, 2):
    for _groups in (64, 128):
        RUNS[f"set3_eta{_eta}_b{_groups}"] = dict(
            MATH2K,
            **ONE_RUN,
            sync_mode="keep",
            max_ahead=_eta,
            batch_groups=_groups,
            n_steps=100 * 32 // _groups,
            eval_every=20 * 32 // _groups,
            n_threads=max(64, _groups),
        )
# Short 1,280-group checks comparing sqrt(B) vs. linear lr scaling.
for _groups, _lrs in ((64, ("4.2e-6", "6e-6")), (128, ("6e-6", "1.2e-5"))):
    for _lr in _lrs:
        RUNS[f"set3_eta1_b{_groups}_lr{_lr}_t{1280 // _groups}"] = dict(
            RUNS[f"set3_eta1_b{_groups}"], lr=float(_lr), n_steps=1280 // _groups
        )
for _eta in (1, 2):
    RUNS[f"set3_eta{_eta}_b128_lr6e-6"] = dict(RUNS[f"set3_eta{_eta}_b128"], lr=6e-6)
RUNS["set3_eta1_b128_lr6e-6_s2027"] = dict(RUNS["set3_eta1_b128_lr6e-6"], seed=2027)
# 3x sample budget (9,600 groups) to test whether ~0.69 is a budget limit.
RUNS["set3_eta1_b128_lr6e-6_long"] = dict(RUNS["set3_eta1_b128_lr6e-6"], n_steps=75)
RUNS["smoke_mb2"] = dict(RUNS["set2_eta1_mb2"], n_steps=3, eval_size=64)

# ---- Mac (MPS) & MiniTorchServer vs. vLLM Engine Benchmark ----
RUNS["mac"] = dict(
    backend="torch",
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    prompt="question_only",
    # Sync only on MPS: concurrent processes on one Apple GPU corrupt gradients (see docs/DESIGN.md).
    sync_mode="wait",
    max_ahead=0,
    n_steps=30,
    batch_groups=8,
    group_size=8,
    max_tokens=384,
    lr=3e-6,
    eval_size=128,
    eval_every=10,
    server_slots=32,
    max_model_len=768,
    microbatch_tokens=1024,  # SDPA memory scales as pack_len^2
    wandb_project="scratch-rl",
)
RUNS["mac_smoke"] = dict(RUNS["mac"], n_steps=3, eval_every=3)
RUNS["gpu_mac"] = dict(RUNS["mac"], microbatch_tokens=8192)
RUNS["gpu_mac_keep"] = dict(RUNS["gpu_mac"], sync_mode="keep", max_ahead=1)
RUNS["gpu_mac_abort"] = dict(RUNS["gpu_mac"], sync_mode="abort", max_ahead=1)
RUNS["gpu_mac_s64"] = dict(RUNS["gpu_mac"], server_slots=64)  # 64 slots = full 8x8 step in flight vs. vLLM
RUNS["gpu_mac_vllm"] = dict(RUNS["gpu_mac"], backend="vllm")
RUNS["gpu_mac_keep_s64"] = dict(RUNS["gpu_mac_keep"], server_slots=64)
RUNS["gpu_mac_keep_vllm"] = dict(RUNS["gpu_mac_keep"], backend="vllm")
RUNS["gpu_vllm_smoke"] = dict(
    QWEN3,
    **ONE_RUN,
    sync_mode="keep",
    max_ahead=1,
    n_steps=10,
    eval_size=128,
    eval_every=5,
    wandb_project="scratch-rl",
)

# ---- Forced <think> & SFT Cold-Start RL ----
THINK8K = dict(
    MATH2K,
    **ONE_RUN,
    sync_mode="keep",
    max_ahead=1,
    prompt="think",
    max_tokens=8192,
    max_model_len=10240,
    microbatch_size=None,
    microbatch_tokens=8192,
    n_steps=40,
    eval_every=10,
)
RUNS["think8k"] = THINK8K  # grade last \boxed{}
RUNS["think8k_strict"] = dict(THINK8K, prompt="think_strict")  # grade only after </think>
# Fast 4k/b16 signal variant (think8k saturated KV cache and took ~30 min per eval).
THINK4K = dict(
    THINK8K,
    max_tokens=4096,
    max_model_len=6144,
    batch_groups=16,
    eval_size=128,
    n_steps=30,
    eval_every=10,
)
RUNS["think4k"] = THINK4K
RUNS["think4k_strict"] = dict(THINK4K, prompt="think_strict")
RUNS["steps4k"] = dict(THINK4K, prompt="steps")
RUNS["think8k_100"] = dict(THINK8K, n_steps=100, eval_every=20)
RUNS["think8k_strict_100"] = dict(RUNS["think8k_strict"], n_steps=100, eval_every=20)
SFT_CKPT = os.environ.get("SFT_CKPT", "checkpoints/sft/sft_openr1_16k/step_00953")
RUNS["sft_think8k_strict"] = dict(
    THINK8K,
    model_id=SFT_CKPT,
    prompt="think_strict",
    batch_groups=16,
    eval_size=128,
    n_steps=30,
    eval_every=10,
)

for _name in (
    "set3_eta1_b64_lr4.2e-6_t20",
    "set3_eta1_b64_lr6e-6_t20",
    "set3_eta1_b128_lr6e-6_t10",
    "set3_eta1_b128_lr1.2e-5_t10",
):
    RUNS[f"{_name}_s2027"] = dict(RUNS[_name], seed=2027)


if __name__ == "__main__":
    sys.path.insert(0, str(SRC))
    from main import BASE_PATH, AsyncConf, run

    name = sys.argv[1] if len(sys.argv) > 1 else None
    conf = AsyncConf(**RUNS[name]) if name else AsyncConf()
    if len(sys.argv) > 2:  # optional vLLM port override
        conf.port = int(sys.argv[2])
    if name:
        conf.out_path = os.path.join(BASE_PATH, ".cache", f"metrics_{name}.jsonl")
    run(conf)
