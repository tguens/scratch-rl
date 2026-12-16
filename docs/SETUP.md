# Setup and Reproducibility

_AI-generated_

How to install the dependencies, run the tutorials and tests, and reproduce the GPU experiments. Run all commands from the repository root.

| Goal | Hardware | Section |
|---|---|---|
| Tutorials and unit tests | Any laptop | [1. Laptop](#1-laptop) |
| Full RL smoke check (`MiniTorchServer`) | Apple silicon Mac | [1. Laptop](#1-laptop) |
| Reproduce GPU experiments (vLLM + trainer) | 2× CUDA GPUs (we used 2× A100 80 GB) | [2. GPUs](#2-gpus) |

## 1. Laptop

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+:

```bash
uv sync --locked --extra wandb
source .venv/bin/activate
```

Keep `--extra wandb` even when running with `WANDB_MODE=disabled`: named runs import `wandb`.

### Tutorials

Run in order (`2_rl_loop.py` loads the checkpoint saved by `1_sampler_trainer.py`):

```bash
python -m tutorials.1_sampler_trainer   # ~1.5 min; pass --sync for synchronous mode
python -m tutorials.2_rl_loop           # ~30 s; pass --loss pg for plain policy gradient
python -m tutorials.3_prompt_feeder     # ~10 s
```

`tutorials/4_continuous_batcher.py` is a reading reference (no runnable `__main__` demo).

### Full RL loop on Apple silicon

Trains Qwen2.5-0.5B-Instruct on GSM8K using `MiniTorchServer` (downloads ~1 GB on first run). On MPS, the loop runs synchronously (`max_ahead=0`, `sync_mode="wait"`) so the two processes take turns on the GPU:

```bash
export WANDB_MODE=disabled         # or log in to wandb
python scripts/runs.py mac_smoke   # 3 steps, ~8 min on an M2 Max
python scripts/runs.py mac         # 30 steps, ~1 h
```

**Use the Mac to verify the code runs, not to measure results.** MPS occasionally produces a corrupted backward gradient without raising an error ([details](DESIGN.md#8-hardware-and-precision-lessons-apple-silicon--mps)). In a clean `mac_smoke` run, `grad` is ~2.40, 0.853, and 1.59 across the 3 steps; a value above `1e6` is this MPS issue.

### Unit tests

```bash
python -m unittest discover -s tests   # 53 tests, ~3 min
```

## 2. GPUs

The vLLM server runs on one GPU and the trainer on the other.

### Install

We used Python 3.12, PyTorch 2.13.0, CUDA 12.9, vLLM 0.32.0, and a recent `uv` (`>= 0.13.15` for `uv pip install --excludes`; older versions such as `uv 0.7.4` and `0.9.0` reject `--excludes`, so run `uv self update` first). Keep vLLM 0.32.0 pinned: it matches PyTorch 2.13.0 and vLLM's weight-transfer API changes across versions.

Start from a base image that already ships PyTorch 2.13.0 and reuse it via `--system-site-packages`. On rented machines, keep the repo, venv, and caches on fast local disk (network volumes are slow and often break `uv` permissions):

```bash
export UV_CACHE_DIR=/root/.cache/uv
export HF_HOME=/root/.cache/huggingface
```

```bash
# 1. Create a venv that inherits the image's torch/CUDA
uv venv --python 3.12 --system-site-packages ~/venv

# 2. Pin exclusions so uv does not overwrite the image's torch/CUDA
python -m pip list --format=freeze | cut -d= -f1 | grep -iE "^(torch|triton|nvidia-|cuda-)" > ~/image_excludes.txt
echo "cuda-python==$(python -c 'import importlib.metadata as m; print(m.version("cuda-bindings"))')" > ~/image_constraints.txt

# 3. Install this repo and vLLM 0.32.0
uv pip install --python ~/venv/bin/python \
  --excludes ~/image_excludes.txt --constraints ~/image_constraints.txt \
  -e ".[gpu,plots,wandb]" --extra-index-url https://wheels.vllm.ai/0.32.0/cu129

# 4. Build flash-attn from source (no prebuilt wheel for torch 2.13)
export CUDA_HOME=/usr/local/cuda
FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=64 uv pip install --python ~/venv/bin/python \
  --excludes ~/image_excludes.txt flash-attn --no-build-isolation

# 5. Verify torch comes from the system image alongside vllm and flash_attn
source ~/venv/bin/activate
python -c "import torch, vllm, flash_attn; print(torch.__version__, torch.__file__)"
```

Step 4 took ~9 min on an A100 box. Set `FLASH_ATTN_CUDA_ARCHS=90` for H100, and lower `MAX_JOBS` if CPU/RAM is tight.

### Launch an experiment

Requires `tmux`. If a `tmux` server is already running, pass environment variables into it (`tmux set-environment -g WANDB_MODE disabled`) before launching. Every experiment is defined in `RUNS` in [`scripts/runs.py`](../scripts/runs.py):

```bash
export WANDB_MODE=disabled
scripts/launch.sh gpu_vllm_smoke 1 0    # <run_name> <vllm_gpu> <trainer_gpu>
tmux attach -t rl                       # Ctrl-b d to detach
```

`scripts/launch.sh` always restarts vLLM before launching the trainer because a server that is already running still holds the weights of the last run. `gpu_vllm_smoke` runs 10 steps (~2 min after server startup; GSM8K 128-question eval moved from 0.67 to 0.77).

Named runs behind [RESULTS.md](RESULTS.md) (GSM8K is committed in `data/gsm8k/`; for MATH runs, build `data/math/` locally first following [`data/README.md`](../data/README.md)):

| Run | Experiment |
|---|---|
| `sync_s2026`, `async1_s2026` (also `s2027`, `s2028`) | GSM8K sync vs. async ($\eta = 1$) |
| `async2_s2026`, `async4_s2026`, `async8_s2026` (and `*_naive_*`) | GSM8K staleness sweep, decoupled vs. naive PPO |
| `math_sync_s2026`, `math_async1_s2026` (also `s2027`) | MATH sync vs. async ($\eta = 1$) |
| `math_async4_s2026`, `math_async4_s2027` (and `*_naive_*`) | MATH staleness $\eta = 4$, decoupled vs. naive PPO |
| `set2_eta1` (and `s2027`, `lr1e-6`, `lr1e-5`, `mb2`, `mb4`, `filter`), `set2_eta2_filter` | MATH 2k-token baseline and ablations (~35 min baseline; ~43–64 min for `mb2`, `mb4`, `filter`) |
| `set3_eta1_b64`, `set3_eta1_b128`, `set3_eta1_b128_lr6e-6_long` | MATH batch-size and 3× budget scaling |
| `gpu_mac_s64`, `gpu_mac_keep_s64`, `gpu_mac_vllm`, `gpu_mac_keep_vllm` | `MiniTorchServer` vs. vLLM benchmark |

Async runs are not bitwise-reproducible even with the same seed because rollout completion order depends on timing.

### Inspecting metrics and logs

Each run writes one JSON record per line to `src/.cache/metrics_<run>.jsonl`. **Rerunning the same name overwrites this file**, so copy it first if you want to keep it.

```bash
python scripts/_ai_summary.py gpu_vllm_smoke
```

Logs go to `~/run_<run>.log` (trainer/sampler) and `~/vllm_<port>.log` (vLLM).

### Verify weight sync

In a sync run, `logp_diff` stays near `0.01`. A sudden jump means vLLM is not receiving updated weights. For a direct standalone check:

```bash
scripts/launch.sh gpu_vllm_smoke 1 0 server-only
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/_ai_check_sync.py \
  --port 8000 --model-id Qwen/Qwen3-1.7B-Base --prompt question_only --n-prompts 2
```

### Troubleshooting and stopping runs

If a run crashes mid-sync, vLLM can remain paused so new requests hang:

```bash
curl -s localhost:8000/is_paused
curl -s -X POST localhost:8000/resume
```

To stop all runs and the vLLM server (note that the `pkill` pattern matches any process whose command line contains `main.py`):

```bash
pkill -f "[m]ain.py"; pkill -f "[s]pawn_main"
python src/utils/vllm_utils.py --port 8000 --kill
```

### SFT cold start (optional)

[`src/main_sft.py`](../src/main_sft.py) runs supervised fine-tuning on OpenR1-Math-220k traces before RL (requires the `sft` extra for `pyarrow`). Checkpoints default to `checkpoints/sft` and `checkpoints/sft_resume`; pass `--save_dir` and `--resume_dir` to store them elsewhere, and set `SFT_CKPT=<checkpoint_dir>` when launching `sft_think8k_strict` in `scripts/runs.py`. Commands for `prepare`, `train`, and `eval` are documented at the top of `src/main_sft.py`.
