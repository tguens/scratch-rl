# System Design

This document explains how `scratch-rl` is structured, how the trainer and sampler coordinate, and why the main engineering choices were made. The goal is the simplest system that still performs well, so that every moving part stays readable. For the RL concepts and loss equations, see [RL101.md](RL101.md); for measured numbers, see [RESULTS.md](RESULTS.md).

_AI-generated, from draft notes_

## 1. Scope and non-goals

`scratch-rl` is a didactic async RL system built for small-scale experiments (CPU/MPS for tutorials and smoke checks, a single 2-GPU node for real runs). It intentionally leaves out production infrastructure such as fault tolerance, elastic scaling, FSDP2/tensor-parallel trainer sharding, and RL mid-run checkpointing. Libraries such as verl and TRL already cover that ground.

## 2. From tutorials to `src/`

The codebase builds the async loop one piece at a time in `tutorials/` (all runnable on a laptop) before assembling the full system in `src/`:

- `tutorials/1_sampler_trainer.py`: Minimal 2-process sampler/trainer loop on the toy arithmetic task. An oracle supplies correct sequences and the trainer runs next-token pretraining, either sync in one process or async with a queue and a shared `policy_version` (no weight transfer yet).
- `tutorials/2_rl_loop.py`: Replaces the oracle with the model itself. Adds rewards, RLOO advantages, `pg` and `tis` losses, a staleness bound, and in-flight weight updates over Gloo between decode steps.
- `tutorials/3_prompt_feeder.py`: Multi-threaded prompt submission into a blocking generation function with a bounded admission gate.
- `tutorials/4_continuous_batcher.py`: Pure-PyTorch continuous-batching server with a slotted KV cache on the tutorial model (a stripped-down version of `MiniTorchServer`).
- `src/`: Full training system with vLLM and `MiniTorchServer` backends, sequence packing, chunked fp32 log-probs, SFT cold start (`main_sft.py`), and JSONL + W&B logging.

Some code appears in both `tutorials/` and `src/` because it was written in the tutorials first and extended for `src/`.

| File | Responsibility |
| --- | --- |
| [`src/main.py`](../src/main.py) | `AsyncConf`, process startup, shared queues and counters |
| [`scripts/runs.py`](../scripts/runs.py) | Named experiment configurations (`RUNS`) and CLI runner |
| [`src/sampler.py`](../src/sampler.py) | Prompt submission, isolated grading, periodic evaluation |
| [`src/trainer.py`](../src/trainer.py) | Batch collection, staleness/reward filtering, packing, optimizer step, weight sync |
| [`src/utils/rl_utils.py`](../src/utils/rl_utils.py) | Advantages, losses (`ppo`, `tis`, `gspo`, `pg`), chunked log-probs, diagnostics |
| [`src/utils/torch_server.py`](../src/utils/torch_server.py) | `MiniTorchServer` (continuous batching) and `TorchWeightSync` |
| [`src/utils/model.py`](../src/utils/model.py) | Custom Qwen2 model with pre-allocated KV cache for `MiniTorchServer` |
| [`src/utils/vllm_utils.py`](../src/utils/vllm_utils.py) | `VLLMServer` HTTP client, server lifecycle, and `VLLMWeightSync` |
| [`src/main_sft.py`](../src/main_sft.py) | Standalone SFT cold-start pipeline (data prep, 2-GPU train, vLLM eval) |

## 3. Two-process architecture

`src/main.py` spawns two processes with `torch.multiprocessing`:

- **Rank 0 (`Trainer`)**: Collects finished rollout groups, computes advantages and loss, updates fp32 master weights, logs metrics, and sends updated weights.
- **Rank 1 (`Sampler`)**: Continuously submits prompts to the generation engine, grades completions, pushes finished groups to the trainer, and runs periodic evaluation.

The generation engine is either a **vLLM server** (a separate process started by `scripts/launch.sh`) or **`MiniTorchServer`** (an engine thread inside rank 1).

```mermaid
flowchart LR
    subgraph Rank1["Rank 1: Sampler Process"]
        D["Dataset (train / eval)"] --> T["ThreadPoolExecutor"]
        G["Grading Pool<br/>(1-worker spawn, 10 s timeout)"]
    end

    S["Generation Engine<br/>vLLM server (separate process)<br/>or MiniTorchServer (thread in rank 1)"]

    subgraph Rank0["Rank 0: Trainer Process"]
        C["Collect & Filter<br/>(staleness <= max_ahead)"] --> P["Pack Microbatches"]
        P --> L["HF Model + Chunked Log-Probs"]
        L --> O["AdamW Step"]
    end

    T -- "prompts" --> S
    S -- "completions + log-probs" --> G
    G -- "async_queue: (version, group)" --> C
    Rank1 -- "eval_queue" --> Rank0
    O -- "WeightSync (NCCL / Gloo)" --> S
    Rank0 -. "mp.Value: policy_version, n_submitted" .- Rank1
```

### Control plane vs. data plane

- **Control plane**: Python `mp.Queue` (`async_queue` carries `(version, list[Sample])` groups, `eval_queue` carries eval results), `mp.Event` (`stop_event`), and shared `mp.Value` counters (`policy_version`, `n_submitted`).
- **Data plane**: Weight tensors travel separately. `VLLMWeightSync` uses HTTP pause/resume control with NCCL weight broadcast (`NCCLTrainerWeightTransferEngine`). `TorchWeightSync` broadcasts flattened parameter buckets over `torch.distributed` — NCCL directly on CUDA GPUs, or Gloo on CPU/MPS (Gloo requires CPU tensors, so MPS weights are copied to CPU for the transfer).

Keeping all $G$ responses for one prompt together in a single queue item preserves the leave-one-out baseline. Each `Sample` carries prompt IDs, generated token IDs, behavior log-probabilities, reward, updates spanned, and grading time.

## 4. Sampler and grading (`src/sampler.py`)

`GSM8KDataset` (used for both GSM8K and MATH) prefetches 64 lines at a time into a deque. Training loops at end of file in the same order; evaluation stops at end of file.

The sampler uses a `ThreadPoolExecutor` (`n_threads`) to keep the engine busy:

1. Pull a prompt from the dataset and call the blocking `server.generate_completions(...)` API for $G$ responses.
2. When a request completes, the main loop grades the group with `grade()`, pushes `(version, list[Sample])` onto `async_queue`, and submits the next prompt.

**Why threads instead of `asyncio`?** Both inference clients are blocking, and worker threads spend almost all their time waiting on HTTP I/O or C++ GPU kernels (which release the GIL). Threads keep the control flow straightforward. Because Python's GIL lets only one thread run Python bytecode at a time, CPU-bound SymPy grading is kept out of the thread pool and moved to its own process. Production engines such as verl use `asyncio`.

**Isolated grading with a hard timeout**: The math grader has an internal 1 s `SIGALRM` timeout, but signals cannot interrupt long C-level SymPy calls — one pathological answer once hung an entire run. `Sampler.grade()` therefore runs the reward function in a dedicated 1-worker `spawn` `mp.Pool` with `get(timeout=10)`. `start_grade_pool` waits for the worker's imports to finish before the 10 s clock starts, so process startup does not eat into the timeout. On timeout, the worker is killed, reward is set to `0`, and a fresh worker starts on the next call. Rollouts use the fast grader; evaluation also runs `math_verify`.

**No sampling filters**: Rollouts sample at temperature `1.0` with no top-k, top-p, or repetition penalty. That way the recorded raw log-probabilities match the exact distribution that sampled the tokens, as importance weighting requires (without these flags, vLLM applies Qwen's default sampling filters).

## 5. Inference backends

Both backends expose the same `generate_completions` interface so `Sampler` is backend-agnostic.

| `sync_mode` | `MiniTorchServer` | `VLLMServer` |
| --- | --- | --- |
| `wait` | Drain active sequences before loading weights. | Drain active requests before transfer. |
| `keep` | Load weights between decode steps; keep existing KV entries. | Freeze active requests, transfer weights, resume with existing KV cache. |
| `abort` | Rebuild active KV caches in one packed prefill after loading weights. | Aborts in-flight requests; dropping and resubmitting them is unfinished. |

### `VLLMServer` (`src/utils/vllm_utils.py`)

Wraps an external vLLM HTTP server (vLLM 0.32.0 on CUDA) with paged attention and continuous batching. All main GPU experiments use it.

In `keep` mode, vLLM must run with `--no-prefix-caching`: the prefix cache cannot be invalidated while in-flight requests are frozen, so new requests would silently reuse prefix KVs computed under old weights. On macOS, vLLM-Metal does not support weight transfer, so Mac runs use `MiniTorchServer`.

### `MiniTorchServer` (`src/utils/torch_server.py`) & custom Qwen2 (`src/utils/model.py`)

A ~1,000-line pure-PyTorch continuous-batching server for Qwen2-family models (CUDA, MPS, and CPU), built to understand how an inference engine works under the hood:

- **Continuous batching with futures**: Request threads enqueue prompts and wait on one `Future` per sequence. One engine thread owns the model, active slots, and KV cache, cycling through `abort → weight update → decode → admit & packed prefill → release_done`. Finished slots are reused immediately without waiting for other sequences.
- **Pre-allocated KV cache**: Two contiguous tensors, $K$ and $V$, each of shape `(n_layers, slots, L_max, H_kv, D_head)`, plus a `seqlens` vector. `alloc()` and `release(slot)` return Python ints with no GPU sync. Every slot reserves `L_max` tokens (no paged KV memory), so it wastes memory rather than compute: attention reads only each slot's real length.
- **Single-copy loading**: The model is initialized on the `meta` device and loaded directly from safetensors with `assign=True` (avoiding a 2× peak RAM spike), then `lm_head` is re-tied.
- **Three attention paths**: Small context dataclasses (`TrainingContext`, `PrefillContext`, `DecodeContext`) dispatch `flash_attn_varlen_func` / `flash_attn_with_kvcache` on CUDA and pure-PyTorch SDPA fallbacks on CPU/MPS.
- **Per-request determinism**: Each sequence gets its own seeded `torch.Generator` (`seed + k`), so outputs do not depend on batching order.

## 6. Trainer (`src/trainer.py`)

The trainer loads a standard Hugging Face `AutoModelForCausalLM` with **fp32 master weights** and **bf16 `torch.autocast` on CUDA** (pure fp32 on CPU/MPS). Keeping master weights in fp32 avoids bf16 rounding of small AdamW updates, which otherwise masks the effective learning rate. Inside autocast, matmuls run in bf16 while softmax, norms, and sums stay in fp32; unlike fp16, bf16 shares fp32's exponent range and needs no `GradScaler`. The optimizer is AdamW (`betas=(0.9, 0.95)`, no weight decay) with gradient clipping at `1.0`.

### Batch, minibatch, microbatch

- **Batch** (`batch_groups` groups): one trainer step and one policy version.
- **Minibatch** (`n_minibatches` per batch, default `1`): one optimizer step. Minibatches partition the batch disjointly (no repeated epochs over the same data).
- **Microbatch** (at most `microbatch_tokens` tokens): one forward/backward pass. Gradients accumulate across microbatches weighted by valid response tokens (or sequence count for GSPO), so `microbatch_tokens` changes memory, not math.
- **Zero-variance skip**: If every advantage in a batch is `0`, the optimizer step is skipped (otherwise Adam's momentum still moves the weights). Weights still sync and the policy version still advances.

### Sequence packing

`_pack_microbatches` concatenates variable-length samples into a single `(1, N)` row up to `microbatch_tokens` tokens, resetting `position_ids` to `0` at every sample boundary:

```text
padding:   A A A A A A A A        packing:   A A A A A A A A B B B C C C C C
           B B B . . . . .        positions: 0 1 2 3 4 5 6 7 0 1 2 0 1 2 3 4
           C C C C C . . .
```

Samples are never split (a sample longer than `microbatch_tokens` runs alone), a microbatch never crosses a minibatch boundary, and packing is greedy in arrival order. Prompt tokens and cross-sample boundary targets are masked out of the loss. Hugging Face detects the position resets and dispatches FlashAttention varlen on CUDA (or block-diagonal SDPA on CPU/MPS), preventing cross-sequence attention.

On MATH (responses up to 2,048 tokens), the earlier padded trainer computed 3.3–3.5× the real tokens; switching to packing + FlashAttention varlen cut train time from ~62 s (61.8 s estimate from run logs; the old padded code was not re-run side by side) to 19.3 s per step (~3×).

### Chunked fp32 log-probs

For each response token $t$ with hidden state $h_t$ and target $y_t$:

$$z_t = W h_t \in \mathbb{R}^V, \qquad \log p(y_t) = z_t[y_t] - \log \sum_{v=1}^{V} e^{z_t[v]}$$

Materializing fp32 logits for $N = 6{,}400$ tokens ($8 \times 800$) and $V \approx 152\text{k}$ takes $N \cdot V \cdot 4\text{ B} \approx 3.9\text{ GB}$, and autograd retains them for backward. Because each row $z_t$ is independent, `rl_utils.chunked_log_probs` processes chunks of $C = 1{,}024$ rows (~0.62 GB) wrapped in `torch.utils.checkpoint` so $z_{\text{chunk}} = W h_{\text{chunk}}$ is recomputed during backward. Chunking without checkpointing saves nothing because autograd still keeps every chunk.

The log-softmax stays in fp32 because summing $152\text{k}$ exponentials in bf16 (~3 significant digits) causes trainer log-probs to drift from vLLM's. On CUDA, `_chunk_log_probs` is compiled with `torch.compile`, fusing the cast, gather, and logsumexp so the fp32 chunk tensor never hits HBM.

Measured on one forward/backward pass (Qwen2.5-0.5B, 8 sequences × 800 tokens, A100):

| Variant | Peak memory | Step time |
| --- | --- | --- |
| Full fp32 logits | 26.9 GB | 218 ms |
| Chunked ($C = 1024$) | 14.2 GB | 250 ms |
| Chunked + `torch.compile` | 12.9 GB | 209 ms |

### Two-layer staleness control

1. **Sampler admission gate**: Estimates the trainer version at which the next submitted group will be consumed:
   $$v_{\text{expected}} = \left\lfloor \frac{n_{\text{submitted}}}{\text{batch\_groups}} \right\rfloor$$
   The sampler submits new prompts only while $v_{\text{expected}} - v_{\text{sampler}} \le \text{max\_ahead}$. Because groups finish out of order, this gate is an estimate that bounds outstanding work without needing a fixed queue capacity.
2. **Trainer filter (`_collect_batch`)**: Enforces the bound by dropping any arriving group with $\text{step} - v_{\text{group}} > \text{max\_ahead}$ (and, when `filter_groups=True`, equal-reward groups up to `4 * batch_groups`), decrementing `n_submitted` so the sampler backfills the freed capacity.

Pairing `max_ahead=0` with `sync_mode="wait"` gives the synchronous baseline.

### Config unrolling convention

Across `src/`, configuration fields are copied into local variables or explicit parameters where they are used instead of hanging a config blob off every class. That keeps static run settings separate from persistent runtime state (and reflects how the codebase grew from simple scripts into config dataclasses).

## 7. Weight sync and evaluation placement

After each batch, the trainer pushes updated weights and blocks until transfer completes:

- **vLLM**: pause → `torch.cuda.synchronize()` → NCCL send → increment `policy_version` → reset prefix cache (`abort`, `wait`) → resume. Advancing the version before resuming guarantees that every request tagged with the new version runs on the new weights.
- **`MiniTorchServer`**: `TorchWeightSync` increments `policy_version` and broadcasts flattened parameter buckets; the engine thread checks the version between decode steps and joins the collective.

**CUDA stream sync fix**: `torch.cuda.synchronize()` before `send_weights()` is required. Without it, the packed NCCL send runs on a separate CUDA stream before `optimizer.step()` finishes, silently shipping a mix of old and new weights (`logp_diff` jumped up to 0.2 in a sync run instead of ~0.01).

**Blocking transfer trade-off**: Blocking the trainer until weights finish transferring keeps the code simple and costs only 0.03–0.17 s per step on 2× A100 NVLink. Double-buffering or relaying weights across workers would matter at larger cluster scales, not here.

**Evaluation inside the sampler process**: Eval runs in rank 1 at `policy_version ∈ {0, eval_every, ..., n_steps}` on the same inference engine while the trainer waits in `wait_eval` so weights stay fixed. This eliminates a second eval model and process. We compared four ways to handle in-flight rollouts during eval:

| Option | Behavior | Trade-off |
| --- | --- | --- |
| **Mix with eval (used)** | Let in-flight rollouts finish alongside eval prompts | Correct and simplest; no extra wait |
| Drain rollouts first | Wait for active rollouts before starting eval | Slightly cleaner timing, adds idle wait |
| Drop KV and re-prefill | Abort rollouts during eval | Breaks `keep` mode's mixed-version KV behavior |
| Serialize KV cache | Save/restore KV around eval | Impractical in vLLM; buys nothing over mixing |

To avoid pausing the trainer altogether, one could evaluate saved checkpoints offline on a separate engine.

## 8. Hardware and precision lessons (Apple Silicon / MPS)

- **CUDA autocast only**: On MPS, bf16 autocast produced non-deterministic, corrupted gradients (norms of `0`, `NaN`, or `7.6e6` where CPU gave `2.4`) and ran slower than fp32 on M2 (2.8 vs. 7.9 TFLOP/s). `TrainerConf.autocast` defaults to `True` on CUDA and `False` on CPU/MPS.
- **No concurrent MPS processes**: Running trainer and sampler simultaneously on one Mac GPU triggers macOS GPU watchdog kills (`ImpactingInteractivity` / GPU Hang), after which PyTorch MPS logs a command-buffer error and keeps going with garbage tensors (log-prob diffs up to 38, ESS near 0). Mac runs therefore use `sync_mode="wait"` and `max_ahead=0` so the two processes take turns.
- **MPS allocator cache**: Variable pack sizes grew the MPS driver cache to ~23 GiB and pushed the Mac into swap (169 s steps). Calling `torch.mps.synchronize()` **before** `torch.mps.empty_cache()` after each microbatch kept memory around ~7.2 GiB without introducing use-after-free gradient corruption.
- **Packing cap on MPS**: Without FlashAttention varlen, SDPA materializes $O(N^2)$ attention matrices per layer, so 4,096-token packs OOM on 32 GB Macs. The Mac preset caps `microbatch_tokens=1024`.
- **Open Mac issue**: Even with all four rules above, an occasional step on MPS still produces a gradient norm above `1e6` (when normal steps are ~2) while loss and log-probs remain right — pointing to a sporadic MPS backward bug (seen in 2 of 3 short runs). Use a Mac to verify the code runs, not to measure results.

## 9. Known limitations

- **Single-node, fixed placement**: One GPU for the trainer and one for the engine; no FSDP2/TP sharding, so the model must fit on one trainer GPU.
- **No RL checkpoint/resume**: `src/main.py` does not save or resume mid-run checkpoints (`src/main_sft.py` does support async checkpointing and `--resume 1`).
- **vLLM `abort` unfinished**: Aborted in-flight requests are not resubmitted yet.
- **`MiniTorchServer` scope**: Qwen2-family models only, static pre-allocated KV cache (no paged attention), no top-k/top-p filtering, and each of the $G$ completions for a prompt is prefilled separately (no prefix sharing).
- **Packing and activation memory**: Packing uses arrival order (sorting by length would pack tighter), and activation checkpointing is applied only to the chunked log-probs head, not transformer layers.
