# scratch-rl

A from-scratch asynchronous RL system in pure PyTorch, built for didactic purposes.

The goal of this project is to build a simple, clear baseline for asynchronous RL that is still performant. It starts with self-contained tutorials targeting one building block at a time; assembled together, they form `src/`. It leaves out production features like fault tolerance, RL checkpointing, and multi-node sharding (there are already many open-source libraries for that).

Note: you can direct an agent to the `AGENTS.md`, or just read the rest of this `README.md`

## Tutorials

The `tutorials/` folder helps build intuition with self-contained exercises meant to run on CPU or Apple silicon:

- [`1_sampler_trainer.py`](tutorials/1_sampler_trainer.py): uses a toy arithmetic sequence generator in place of the sampler, and the policy trains with next-token prediction. The sampler and trainer run in separate processes. The trainer only sends a `policy_version` to the sampler; there is no weight sync yet.
- [`2_rl_loop.py`](tutorials/2_rl_loop.py): a simplified sampler-trainer loop extending tutorial 1. The sampler starts from the pretrained checkpoint, uses a fixed-size KV cache, and checks for weight updates before each decode step. The trainer grades rollouts, computes RLOO advantages, and updates the policy with truncated importance sampling. *No continuous batching here.*
- [`3_prompt_feeder.py`](tutorials/3_prompt_feeder.py): a `ThreadPoolExecutor` continuously submitting prompts to a blocking `sample_function` (the same pattern used in front of the generation engine).
- [`4_continuous_batcher.py`](tutorials/4_continuous_batcher.py): a pure-PyTorch inference engine supporting continuous batching with a slot-based KV cache. Meant for reading; `MiniTorchServer` extends it.

On the toy arithmetic task (local CPU/Apple Silicon runs saved in `assets/metrics/tutorial_runs.csv`), Tutorial 1 pretrains the model to ~0.81 exact match and Tutorial 2 RL lifts it to ~0.90 overall (0.55 to 0.63–0.69 on harder lengths 21–40). Rebuild this figure from the saved CSV with `python scripts/_ai_plot_results.py` (requires `--extra plots`), or run fresh local CPU tutorials into `assets/plots/tutorials_live.png` with `python scripts/_ai_plot_tutorials.py`:

![Tutorial 1 pretraining loss and Tutorial 2 RL exact match on the toy arithmetic task](assets/plots/tutorials.png)

## High-level design

At a high level, `src/` extends the tutorials to train Qwen and OLMo models on GSM8K and MATH across two processes (`torch.multiprocessing`):

- A **sampler** (`src/sampler.py`) that uses worker threads to fetch prompts and send them to a generation engine. Completed groups are graded (in a separate worker process) and pushed into a shared queue along with their log-probabilities, rewards, and policy version. Evaluation also runs in the sampler process on the same engine to avoid a second model copy.
- A **trainer** (`src/trainer.py`) that pops groups from the queue, drops stale groups (and optionally equal-reward groups), packs variable-length samples into microbatches, and runs AdamW on fp32 master weights (with bf16 autocast on CUDA). After the step, it sends the updated weights back to the engine.
- **Coordination** (`src/main.py`) between trainer (rank 0) and sampler (rank 1) happens only through shared queues/counters (`async_queue`, `eval_queue`, `policy_version`, `n_submitted`) and weight sync (NCCL on CUDA, Gloo via CPU tensors on CPU/MPS).

A few design details worth highlighting (full write-up in [docs/DESIGN.md](docs/DESIGN.md), RL math in [docs/RL101.md](docs/RL101.md)):

- We use both [vLLM](https://github.com/vllm-project/vllm) (`src/utils/vllm_utils.py`, used for all main GPU runs) and our own pure-PyTorch continuous batcher, `MiniTorchServer` (`src/utils/torch_server.py` + `src/utils/model.py`), for Qwen2 models. `MiniTorchServer` is essentially a cheap vLLM (~1,000 lines): it pre-allocates fixed max-length KV slots (no paged memory) and uses ragged attention kernels (`flash_attn` on CUDA, SDPA on CPU/MPS) so it does not waste compute on padding.
- Weight updates support `keep` (PipelineRL-style: pause, load new weights, keep the existing KV cache), `abort` (AReaL-style: recompute the KV cache on `MiniTorchServer`; **unfinished on vLLM!!**), and `wait` (finish active requests before loading weights).
- Staleness is controlled: 1) with a sampler-side gate (`n_submitted // batch_groups - weight_version <= max_ahead`) that avoids submitting prompts that we know will be stale (but only the trainer knows for sure if we have multiple samplers..), and the trainer drops any group that still arrives older than `max_ahead`.
- Samples are packed into a single `(1, N)` sequence with reset position IDs so FlashAttention varlen (or block-diagonal SDPA on CPU/MPS... just an alternative for testing) avoids cross-sequence attention and padding waste.
- Log-probabilities are computed in 1,024-token chunks with `torch.utils.checkpoint` and `torch.compile` on CUDA (peak logits memory ~4 GB to ~0.6 GB; total step memory ~27 GB to ~13 GB on A100).

## Experiments and results

All GPU runs used 2× A100 80 GB (one GPU for the trainer, one for vLLM) with RLOO advantages, fp32 master weights with bf16 autocast, and decoupled PPO unless noted. Most settings ran with a single seed, so small differences should be read with care. Full tables, additional plots (engine benchmark, systems optimizations), and uncertainty notes are in [docs/RESULTS.md](docs/RESULTS.md); raw metrics CSVs live in `assets/metrics/`.

### 1. MATH 500

On MATH500, async RL (`lr = 3e-6`, 2,048-token responses) lifts `Qwen3-1.7B-Base` from ~0.55 to **0.688** (2 seeds: 0.682, 0.694) and plateaus around ~0.69 across batch sizes and a 3× sample budget (peaking at 0.716, steps 40–75 mean 0.690, final 0.664). For rough context, the [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (Table 20) reports 73.0 for post-trained `Qwen3-1.7B` in non-thinking mode under sampled decoding (not directly comparable to our greedy 2k eval). Learning rate controls stability (`lr = 1e-5` peaks at step 20 and collapses to 0.504; `lr = 1e-6` converges slower).

![MATH500 accuracy vs. training step across learning rates and vs. prompts seen across batch sizes](assets/plots/math500.png)

![MATH500 final accuracy across all runs on Qwen3-1.7B-Base](assets/plots/ablations.png)

### 2. Note on system(s)

Overlapping rollouts with training (`max_ahead = 1`) removes trainer idle wait completely in our setup (8 s to 0 s on GSM8K; 22 s to 0 s on MATH), cutting wall time by **1.5×** with no clear accuracy loss. At higher staleness (`max_ahead = 8`, 1 seed), decoupled PPO holds at 0.530 while naive PPO drops to 0.465.

On the main 2× A100 runs with vLLM (1B–1.7B models, responses up to 1k tokens), the trainer is the bottleneck. In sync mode, the trainer spends ~20 s training vs. ~8 s waiting on GSM8K, and ~50 s training vs. ~20 s waiting on padded MATH. With async ($\eta$ = 1), rollout wait drops to 0s. The bottleneck moves to the sampler with:

- MiniTorchServer runs (Qwen2.5-0.5B): the trainer takes ~1 s per step while rollout wait stays ~4 s even at $\eta$ = 1
- Dynamic group filtering (DAPO): dropping ~55% of groups doubles the rollouts needed per step.
- Long reasoning traces (think8k, 8k tokens): KV-cache pressure slows vLLM down.

![Trainer step-time breakdown for sync vs. async and GSM8K accuracy across staleness bounds](assets/plots/async.png)

### 3. Summary table

| Experiment | Model / Task | Key result | Takeaway |
| --- | --- | --- | --- |
| Sync vs. async RL (GSM8K) | OLMo-2-1B (3 seeds) | 0.542 sync vs. 0.538 async | 1.5× faster (40 vs. 59 min) with matching accuracy (−0.5 pp, 95% CI −5.7 to +4.8 pp) |
| Sync vs. async RL (MATH500) | Qwen3-1.7B-Base (2 seeds) | 0.654 sync vs. 0.649 async | 1.5× faster (86 vs. 130 min) as trainer wait drops from 22 s to 0 s |
| High-staleness off-policy loss | OLMo-2-1B / GSM8K (1 seed) | 0.530 decoupled vs. 0.465 naive ($\eta=8$) | Both match up to $\eta=4$; decoupled PPO held up better at $\eta=8$ (1 seed each) |
| Learning rate, batch size & 3× budget | Qwen3-1.7B-Base / MATH500 | 0.688 baseline (2 seeds); ~0.69 plateau | 3× budget peaks at 0.716 (late mean 0.690, final 0.664); `lr = 1e-5` collapses; see [docs/RESULTS.md](docs/RESULTS.md) |
| Multiple updates & dynamic filtering | Qwen3-1.7B-Base / MATH500 | 0.682 (2 updates / DAPO); 0.644 (4 updates) | Extra updates or dropping equal-reward groups add wall time without beating baseline |
| Forced `<think>` RL & SFT cold start | Qwen3-1.7B-Base / MATH500 | SFT 3 ep: 0.604 (sampled 8k) | Base RL closed `</think>` in 0 of 16 inspected answers; SFT looped on ~29% of answers and short RL did not fix it |
| `MiniTorchServer` vs. vLLM | Qwen2.5-0.5B-Instruct / GSM8K | 1.55 s/step (vLLM) vs. 4.78 s/step (`MiniTorchServer`) | vLLM is 2.2–3.1× faster per step; both match trainer log-probs (~0.01); open step-0 reward gap |
| Sequence packing & chunked log-probs | Qwen3-1.7B & Qwen2.5-0.5B (A100) | ~3× faster MATH step; −52% peak memory | Packing cuts step time (~62 s to ~19 s); chunked + compiled log-probs cut memory (~27 GB to ~13 GB) |

## Reproducibility

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+. Run all commands from the repository root.

On a laptop (tutorials and unit tests):

```bash
uv sync --locked --extra wandb
source .venv/bin/activate

python -m tutorials.1_sampler_trainer   # ~1.5 min, saves checkpoint for tutorial 2
python -m tutorials.2_rl_loop           # ~30 s
python -m tutorials.3_prompt_feeder     # ~10 s
python -m unittest discover -s tests    # 53 tests, ~3 min
```

On an Apple silicon Mac (`MiniTorchServer` on Qwen2.5-0.5B-Instruct, sync only on MPS):

```bash
WANDB_MODE=disabled python scripts/runs.py mac_smoke   # 3 steps, ~8 min
```

On 2× CUDA GPUs (vLLM + trainer). See [docs/SETUP.md](docs/SETUP.md) for the torch 2.13 / vLLM 0.32 / `flash-attn` install and every named run in `scripts/runs.py`:

```bash
export WANDB_MODE=disabled              # forwarded into tmux by launch.sh
scripts/launch.sh gpu_vllm_smoke 1 0    # <run_name> <vllm_gpu> <trainer_gpu>
tmux attach -t rl
```

## Known limitations

- Single-node only: one GPU for the trainer, one for the engine, fixed split, no FSDP2/TP.
- No mid-run RL checkpointing or resume (`src/main_sft.py` supports async checkpointing and `--resume 1`).
- vLLM `abort` mode is unfinished (aborted in-flight requests are not resubmitted yet).
- `MiniTorchServer` only supports Qwen2-family models, uses static pre-allocated KV slots (no paged memory, no prefix sharing across group samples), and does not implement top-k/top-p.
- Sequence packing uses arrival order instead of sorting by length, and there is no layer activation checkpointing outside chunked log-probs.

## Next steps

- LoRA + on-policy distillation (OPD)
- Delta weight compression during weight sync
- Multi-GPU trainer sharding (FSDP2) with weight resharding
- Finishing vLLM `abort` mode (resubmitting aborted in-flight requests)
- Prefix sharing across group completions in `MiniTorchServer`
- Tracking down the vLLM vs. `MiniTorchServer` step-0 reward gap
- Similar pure torch-python (didactic purpose) orchestration for long-horizon trajectories (KV-cache residency, stateful sandboxes, rollout regimes...)

## Documentation

The supporting documentation below is partially AI-generated (`RESULTS.md` and `SETUP.md` are fully AI-generated; the others were cleaned up from my notes) and checked against the code and metrics:

| Document | Content |
| --- | --- |
| [docs/RL101.md](docs/RL101.md) | Async RL intuition, step-time bottlenecks, RLOO advantages, losses (decoupled/naive PPO, TIS, GSPO, PG), diagnostics |
| [docs/DESIGN.md](docs/DESIGN.md) | Two-process architecture, `MiniTorchServer` vs. vLLM, packing, chunked fp32 log-probs, weight sync, MPS lessons |
| [docs/RESULTS.md](docs/RESULTS.md) | Experiment tables, ablations, figures, uncertainty notes |
| [docs/SETUP.md](docs/SETUP.md) | Laptop/Mac and 2× GPU install, reproducing named runs, troubleshooting |

## References

- [AReaL](https://arxiv.org/abs/2505.24298) (decoupled PPO) and [PipelineRL](https://arxiv.org/abs/2509.19128) (in-flight weight updates, truncated IS).
- Inspired by [Stanford CS336, Assignment 5](https://github.com/stanford-cs336/assignment5-alignment) (alignment RL setup and prompt format).
- [`src/utils/drgrpo_grader.py`](src/utils/drgrpo_grader.py) from [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) ([Apache 2.0](third_party/LICENSE-APACHE-2.0)).
- Code in this repository is MIT-licensed ([`LICENSE`](LICENSE)), except the third-party components above.
- Datasets (provenance and licenses in [`data/README.md`](data/README.md)): [GSM8K](https://github.com/openai/grade-school-math), [MATH](https://github.com/hendrycks/math), and [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k).
- AI assistants wrote the test suite, the `_ai_*` scripts, the supporting documentation, and functions marked AI-generated, and helped run experiments.
