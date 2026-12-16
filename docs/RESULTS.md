# Experiment Results

All GPU experiments ran on **2× A100 80 GB** (one GPU for the trainer, one for vLLM) with RLOO advantages, fp32 master weights with bf16 autocast, and decoupled PPO unless noted. Sync runs use $\eta = 0$ with `sync_mode="wait"`; async runs use `sync_mode="keep"` (PipelineRL style). Most settings ran with a single seed, so read small differences cautiously. Concepts and loss definitions are in [RL101.md](RL101.md); system details are in [DESIGN.md](DESIGN.md).

_AI-generated_

## What worked and what did not

**Worked:**
- **Async RL ($\eta = 1$) cut wall time by 1.5× with no clear accuracy loss.** Trainer wait time dropped from ~8 s to 0 s per step on GSM8K and from ~22 s to 0 s on MATH. On GSM8K (3 seeds each), async − sync accuracy was **−0.5 pp** (95% unpaired $t$-interval: **−5.7 to +4.8 pp**), consistent with parity, though 3 seeds cannot rule out a ~5 pp gap.
- **Decoupled PPO did better than naive PPO at high staleness ($\eta = 8$, 1 seed each).** On GSM8K at $\eta = 8$, decoupled PPO held at **0.530** while naive PPO fell to **0.465** (with lower train reward and shorter responses across $\eta \in \lbrace 2, 4, 8 \rbrace$). Up to $\eta = 4$, both were within noise.
- **Sequence packing sped up MATH training steps by ~3×.** Padded batches computed 3.3–3.5× real tokens; switching to packed FlashAttention varlen cut step time from **~62 s** (61.8 s estimate from run logs; the old padded code was not re-run) to **19.3 s** at matching MATH500 accuracy.
- **`lr = 3e-6` with fp32 master weights** was stable across OLMo-2-1B, Qwen2.5-0.5B, and Qwen3-1.7B-Base.
- **`MiniTorchServer` matched trainer log-probs (`logp_diff` 0.009–0.010)** and synced weights faster than vLLM (0.03–0.06 s vs. 0.14–0.16 s), while vLLM had **2.2–3.1× shorter step times** (2.4–3.2× throughput).

**Did not work (or stayed open):**
- **`lr = 1e-5` collapsed** on all three models with fp32 master weights (MATH500 peaked at 0.636 at step 20 and fell to 0.504 by step 100).
- **4 optimizer steps per batch (`n_minibatches = 4`) degraded accuracy** (0.644 vs. 0.688 baseline); 2 steps matched the baseline at +43% step time.
- **Dynamic group filtering (DAPO) slowed training without helping.** Dropping zero-variance groups (~55% of groups) gave 0.682 ($\eta = 1$) and 0.674 ($\eta = 2$) vs. 0.688 baseline, at 1.5–2.0× slower wall time.
- **RL from Qwen3-1.7B-Base plateaued around ~0.69 on MATH500.** Larger batches (64, 128) and a 3× sample budget (9,600 groups) did not sustain gains above ~0.69 (the 3× run peaked at 0.716 at step 40, averaged 0.690 across steps 40–75, and ended at 0.664).
- **Forced `<think>` prompts and SFT cold start did not beat plain RL.** Base RL closed `</think>` in 0 of 16 inspected eval answers; SFT on 16k DeepSeek-R1 traces looped on ~27–30% of sampled responses at 8k tokens (0.572–0.604 MATH500), and 30 steps of follow-up RL did not reduce the looping.
- **Open discrepancy: vLLM gave slightly lower rewards than `MiniTorchServer` from step 0** on identical weights (0.42–0.43 vs. 0.46–0.48 eval on 128 GSM8K questions). Cause is still unknown.

![Trainer step-time breakdown for sync vs. async and GSM8K accuracy across staleness bounds](../assets/plots/async.png)

*Left: mean trainer step time split into train, rollout wait, and weight sync (~0.2 s) for sync ($\eta = 0$) vs. async ($\eta = 1$). Async removes rollout wait and cuts wall time 1.5× (40 vs. 59 min on GSM8K; 86 vs. 130 min on MATH). Right: GSM8K greedy accuracy on OLMo-2-1B across staleness bounds (translucent dots show individual seeds at $\eta \in \lbrace 0, 1 \rbrace$). Decoupled PPO holds at 0.530 at $\eta = 8$ while naive PPO drops to 0.465 (1 seed each).*

## 1. Async ($\eta = 1$) cuts wall time 1.5×; decoupled PPO holds at $\eta = 8$

100 steps, 32 groups × 8 rollouts, `lr = 3e-6`. Greedy eval on full GSM8K (1,319 questions; step-0 ~0.14) and MATH500 (500 questions, max 1,024 tokens; step-0 0.54–0.57).

| Task & Model | Setting | Final Eval | Wall Time | Mean `logp_diff` |
|---|---|---|---|---|
| GSM8K · OLMo-2-1B | Sync ($\eta = 0$, 3 seeds) | **0.542** (0.524, 0.535, 0.568) | 59 min | 0.007 |
| GSM8K · OLMo-2-1B | Async ($\eta = 1$, 3 seeds) | **0.538** (0.511, 0.547, 0.555) | **40 min (1.5×)** | 0.010–0.011 |
| GSM8K · OLMo-2-1B | Async $\eta = 2 / 4 / 8$ (Decoupled, 1 seed each) | 0.535 / 0.531 / **0.530** | 37 / 43 / 38 min | 0.017 / 0.034 / 0.077 |
| GSM8K · OLMo-2-1B | Async $\eta = 2 / 4 / 8$ (Naive PPO, 1 seed each) | 0.531 / 0.529 / **0.465** | 37 / 39 / 40 min | 0.013 / 0.020 / 0.040 |
| MATH · Qwen3-1.7B-Base | Sync ($\eta = 0$, 2 seeds) | **0.654** (0.654, 0.654) | 130 min | 0.007 |
| MATH · Qwen3-1.7B-Base | Async ($\eta = 1$, 2 seeds) | **0.649** (0.652, 0.646) | **86 min (1.5×)** | 0.008 |
| MATH · Qwen3-1.7B-Base | Async $\eta = 4$ (Decoupled, 2 seeds) | 0.650 (0.658, 0.642) | 110 min | – |
| MATH · Qwen3-1.7B-Base | Async $\eta = 4$ (Naive PPO, 2 seeds) | 0.659 (0.662, 0.656) | 98 min | – |

Because these runs are **trainer-bound** ($T_{\text{train}} > T_{\text{rollout}}$), $\eta = 1$ already hides all rollout latency; larger $\eta$ adds off-policyness with no further speedup. Two experiments shared the two GPUs during this sweep, so wall times compare sync vs. async rather than measuring peak single-run throughput.

**Counter-evidence from an older toy test:** on the tutorials' arithmetic task with forced staleness $k$ (200 steps, 3 seeds, code since removed), plain PG dropped from 0.62 at $k = 0$ to 0 at $k = 64$, while naive PPO retained the highest exact match at $k = 64$ (0.39), ahead of truncated IS (equivalent to decoupled PPO with 1 optimizer step per batch). That test's decoupled PPO run used 4 optimizer steps per batch, confounding objective with update count.

## 2. MATH500 plateaus near 0.69 across lr, batch size, and 3× budget

Qwen3-1.7B-Base trained on MATH (responses up to 2,048 tokens), greedy MATH500 eval (step-0 ~0.55). All runs are async ($\eta = 1$) unless noted, using the packed trainer.

| Condition | Seeds | Steps (Budget) | Final MATH500 | s/step | Outcome |
|---|---|---|---|---|---|
| Baseline (`lr = 3e-6`) | 2 | 100 (3.2k groups) | **0.688** (0.682, 0.694) | 19.3 s | Reference |
| `lr = 1e-6` | 1 | 100 (3.2k groups) | 0.664 | 20.9 s | Slower early learning, lower final score |
| `lr = 1e-5` | 1 | 100 (3.2k groups) | **0.504** | 20.6 s | Peaks at step 20 (0.636), then collapses |
| 2 / 4 optimizer steps per batch | 1 each | 100 (3.2k groups) | 0.682 / 0.644 | 27.6 / 26.0 s | 2 steps match baseline (+43% time); 4 steps degrade |
| Dynamic filter ($\eta = 1$ / $\eta = 2$) | 1 each | 100 (3.2k groups) | 0.682 / 0.674 | 38.4 / 29.6 s | Drops ~55% of groups; no gain, slower wall time |
| Batch 64 / 128 (`lr = 3e-6`) | 1 each | 50 / 25 (3.2k groups) | 0.674 / 0.658 | 36.2 / 75.3 s | No gain at fixed budget |
| 3× budget (batch 128, `lr = 6e-6`) | 1 | 75 (9.6k groups) | **0.690** (steps 40–75 mean) | 83.6 s | Peaks at 0.716 (step 40), ends at 0.664 (step 75) |

Two-seed short checks on batch 64 and 128 showed no clear winner between $\sqrt{B}$ and linear learning-rate scaling; at batch 128, `lr > 3e-6` learned faster early.

![MATH500 final accuracy across runs on Qwen3-1.7B-Base](../assets/plots/ablations.png)

*Final MATH500 accuracy relative to step-0 base (0.542, mean of the two baseline runs). Translucent black dots show the two baseline seeds (0.682, 0.694; mean 0.688). All RL runs use greedy decoding; SFT cold start (3 epochs, 0.604) was evaluated sampled ($T = 0.6, p = 0.95$, max 8k tokens) and is not directly comparable to greedy RL. The 3× budget run peaked at 0.716 (step 40), averaged 0.690 across steps 40–75, and ended at 0.664 (step 75).*

![MATH500 accuracy vs. training step across learning rates and vs. prompts seen across batch sizes](../assets/plots/math500.png)

*Left: learning-rate sweep at $B = 32$ (faint lines show both seeds of the `lr = 3e-6` baseline); `lr = 1e-5` peaks at step 20 (0.636) and collapses to 0.504. Right: batch-size scaling ($B = 32, 64, 128$) and 3× sample budget ($B = 128, \mathrm{lr} = 6 \times 10^{-6}$); all stable runs plateau near ~0.69 under greedy 2k-token eval (for rough reference, the [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), Table 20, reports **73.0** for post-trained Qwen3-1.7B in non-thinking mode under Qwen's sampled evaluation protocol, which is not directly comparable).*

## 3. vLLM is 2.2–3.1× faster per step than `MiniTorchServer`, with an open reward gap

Qwen2.5-0.5B-Instruct on GSM8K (8 prompts × 8 rollouts, 384 max tokens, 30 steps, 2× A100, 1 seed each). Step times are means over steps 1–29:

| Engine & Mode | Total (s) | wait / train / sync (s) | Throughput | Mean `logp_diff` |
|---|---|---|---|---|
| `MiniTorchServer` (32 slots, sync) | 9.94 | 8.88 / 0.99 / 0.06 | 1,411 tok/s | 0.0093 |
| `MiniTorchServer` (64 slots, sync) | 6.30 | 5.22 / 1.01 / 0.06 | 2,232 tok/s | 0.0092 |
| `MiniTorchServer` (64 slots, keep $\eta = 1$) | 4.78 | 3.77 / 0.99 / 0.03 | 2,634 tok/s | 0.0100 |
| **vLLM (sync)** | **2.85** | 1.63 / 1.06 / 0.16 | 5,359 tok/s | 0.0085 |
| **vLLM (keep $\eta = 1$)** | **1.55** | 0.47 / 0.95 / 0.14 | 8,410 tok/s | 0.0107 |

![Trainer step-time breakdown and rollout throughput for MiniTorchServer vs. vLLM](../assets/plots/engines.png)

*Qwen2.5-0.5B-Instruct on GSM8K (2× A100, steps 1–29). Left: mean trainer step time (train ~1.0 s, rollout wait, and weight sync 0.03–0.16 s). Right: rollout throughput; vLLM reaches 5,359 tok/s (sync) and 8,410 tok/s ($\eta = 1$), 2.2–3.1× faster per step than `MiniTorchServer` (1.55 vs. 4.78 s in keep mode).*

![Peak A100 memory for fp32 log-probs and MATH trainer step time for padded vs. packed batches](../assets/plots/systems.png)

*Left: peak A100 memory on one forward/backward pass (Qwen2.5-0.5B, 8 × 800 tokens): full fp32 logits 26.9 GB (218 ms), chunked $C = 1024$ 14.2 GB (250 ms), chunked + `torch.compile` 12.9 GB (209 ms, −52% memory). Right: MATH trainer step time (Qwen3-1.7B-Base, responses up to 2,048 tokens) drops from 61.8 s padded (estimate from run logs; old padded code was not re-run) to 19.3 s packed with FlashAttention varlen (~3× faster).*

vLLM has 2.2× shorter step time in sync mode (2.4× throughput) and 3.1× shorter step time with $\eta = 1$ (3.2× throughput), while `MiniTorchServer` is ~1,000 lines of PyTorch with faster weight sync (direct `torch.distributed` broadcast vs. vLLM HTTP pause/resume + NCCL). *Open issue:* on identical weights, vLLM gave lower train reward (0.43 vs. 0.47) and lower step-0 eval (0.42–0.43 vs. 0.46–0.48 on 128 questions).

## 4. Forced `<think>` prompts and SFT cold start did not beat plain RL

We tested two ways to get Qwen3-1.7B-Base to reason inside `<think>...</think>` before answering (1 seed each):

- **RL from Base with `<think>` (`think4k`, `think4k_strict`):** did not induce thinking (`</think>` closed in 0 of 16 inspected eval answers). Forcing `<think>` dropped step-0 eval from 0.648 (control) to 0.266; RL recovered to ~0.695 by ignoring the tag. Strict grading (reward only after `</think>`) got 0.0 reward every step (128 MATH500 questions, SE ~0.04).
- **SFT cold start on DeepSeek-R1 traces from OpenR1-Math-220k (`src/main_sft.py`, 16k samples):** learned the format (when `</think>` closed, greedy accuracy was **90%**), but often looped until the 8k cap (`</think>` closed in 54% of greedy answers after 2 epochs, and 71–74% of sampled answers at $T = 0.6, p = 0.95$ on MATH500):
  - 2 epochs: **0.572** (`</think>` closed 70.6%, cut 30.0%)
  - 2 epochs on filtered traces ($\le 6{,}144$ tokens, low 10-gram repeat, $\le 15$ "Wait"): **0.584** (closed 74.0%, cut 26.8%)
  - 3 epochs: **0.604** (closed 72.2%, cut 28.8%)
- **Short RL from the 2-epoch SFT checkpoint (30 steps, `think_strict`):** stable (ESS 0.998), but 32–34% of training responses were still cut and greedy eval moved from 0.477 to 0.453 (128 MATH500 questions, SE ~0.04).

## Notes on uncertainty and data

- Most settings ran with a single seed. Single-eval binomial standard error is ~0.02 on MATH500 ($n = 500$) and ~0.014 on GSM8K ($n = 1{,}319$). Across seeds on GSM8K, final eval SD is ~0.023. Single-seed differences of a few points are noisy.
- All RL evals use greedy decoding; SFT evals use sampling ($T = 0.6, p = 0.95$) and are not directly comparable to greedy RL scores.
- The GSM8K sync vs. async interval (−0.5 pp, 95% CI −5.7 to +4.8 pp) is an unpaired Student $t$-interval ($n = 3$ per arm, $\text{df} = 4$). Seeds are treated as unpaired because async timing changes which rollouts enter each batch.
- `assets/metrics/async_runs.csv` holds the Set 1 values (the raw JSONL logs were lost); Sets 2–3 and the engine benchmark were checked against the raw metrics JSONL files.
- Figure data and summary CSVs live in [`assets/metrics/tutorial_runs.csv`](../assets/metrics/tutorial_runs.csv), [`assets/metrics/async_runs.csv`](../assets/metrics/async_runs.csv), [`assets/metrics/math500_evals.csv`](../assets/metrics/math500_evals.csv), [`assets/metrics/ablation_summary.csv`](../assets/metrics/ablation_summary.csv), [`assets/metrics/engine_bench.csv`](../assets/metrics/engine_bench.csv), and [`assets/metrics/systems_bench.csv`](../assets/metrics/systems_bench.csv). Rebuild all six figures (PNG and PDF in `assets/plots/`) with `python scripts/_ai_plot_results.py` (requires `uv sync --locked --extra plots`).

## Full run diagnostics (archived)

The full multi-panel diagnostic dashboards from the original Set 1 sweeps are preserved under `assets/plots/diagnostics/`. Each 16-panel dashboard plots all runs together across training reward (vs. time and vs. step), eval accuracy, trainer wait/compute time, trainer and vLLM GPU utilization and memory, vLLM KV-cache and in-flight requests, `logp_diff`, ESS, staleness, weight updates spanned, and response length.

*Note: the raw JSONL and `nvidia-smi pmon`/vLLM logs from these sweeps were lost, so these archived PNGs cannot be reproduced without re-running the experiments.*

- [GSM8K Set 1 time series (all 12 runs)](../assets/plots/diagnostics/gsm8k_timeseries.png)
- [GSM8K Set 1 per-run distributions (all 12 runs)](../assets/plots/diagnostics/gsm8k_boxes.png)
- [MATH Set 1 time series (all 8 runs)](../assets/plots/diagnostics/math_timeseries.png)
- [MATH Set 1 per-run distributions (all 8 runs)](../assets/plots/diagnostics/math_boxes.png)
