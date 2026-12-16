"""AI-Generated file

SFT cold start: teach Qwen3-1.7B-Base the thinking format
(<think> ... </think> answer \\boxed{}) on DeepSeek-R1 traces, before RL with think_strict.

Data: open-r1/OpenR1-Math-220k, "default" split (93,733 problems, Apache 2.0; R1 traces
checked by math-verify). We keep, per problem, the shortest correct and complete trace that
closes </think> and has a \\boxed{} answer; drop MCQ; drop traces longer than max_len tokens
(prompt + response); drop problems that overlap MATH500 or AIME24 (decontamination).
Format: the same prompt as the RL "think" runs (prompts/think.prompt, Qwen3 chat template,
the prompt ends with "<think>\\n"), so `prompt="think_strict"` RL can start from the checkpoint.

Setup (once; see docs/SETUP.md for the GPU environment):
    uv pip install "pyarrow>=15"   # parquet reader (extra "sft")
    export WANDB_MODE=disabled     # or log in to wandb

Reproduce (from src/):
    # 1. Download (~2.1 GB) + filter + decontaminate -> .cache/sft/openr1_math.jsonl (CPU, ~5 min)
    python main_sft.py prepare
    # 2. Train: 2 GPUs (data parallel, one process per GPU) or 1 GPU (python main_sft.py train)
    python -m torch.distributed.run --nproc_per_node 2 main_sft.py train --name sft_openr1_16k  # = torchrun (the venv has no torchrun script)
    # Variants (2026-11-20, one GPU each: CUDA_VISIBLE_DEVICES=k python main_sft.py train ...):
    #   3 epochs:  --name sft_openr1_16k_3ep --epochs 3 --save_every 200
    #   clean 6k:  prepare --max_len 6144 --max_rep 0.02 --max_wait 15 \
    #                --data_path .cache/sft/openr1_math_clean6k.jsonl, then
    #              train --name sft_clean6k_16k --data_path <same> --save_every 200
    # Smoke test (~5 min): --name sft_smoke --n_samples 256 --epochs 1 --max_steps 5 --save_every 2
    # Box or run died: the same command + --resume 1 (continues from the last resume state)
    # 3. Eval (1 GPU, vLLM offline, greedy): MATH500 / AIME24, both graders, </think> rate
    python main_sft.py eval --name sft_openr1_16k --bench math500            # latest checkpoint
    python main_sft.py eval --model <checkpoint dir> --bench aime24
    python main_sft.py eval --model Qwen/Qwen3-1.7B-Base --bench math500   # baseline
    # 4. RL from the checkpoint: a RUNS entry in scripts/runs.py with model_id=<checkpoint dir>,
    #    prompt="think_strict" (the vLLM server loads the same dir).

Outputs (override save_dir/resume_dir to a persistent volume on cloud instances):
    <save_dir>/<name>/step_<k>/      HF checkpoint (bf16, ~3.4 GB): every save_every steps, each
                                     epoch end, the last step; all kept (load: model_id=<dir>)
    <save_dir>/<name>/latest         name of the last checkpoint dir
    <save_dir>/<name>/metrics.jsonl  train records (also .cache/metrics_<name>.jsonl, wandb)
    <save_dir>/<name>/run.json       conf, git commit, data sha256 + prepare stats
    <resume_dir>/<name>/state.pt     fp32 weights + AdamW + step (~20 GB, last one only)
Each save writes <dir>.tmp, then renames: a crash during a save leaves the previous one intact.

Train: fp32 weights + bf16 autocast, AdamW, packed microbatches (flash-attn varlen), loss =
mean NLL over the response tokens of the optimizer step (token-level), linear warmup + cosine.
2 GPUs: each rank runs its share of the step's microbatches, then one all-reduce of the
gradients (plain torch.distributed; FSDP2 is not needed: 1.7B in fp32 + Adam = ~27 GB).
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, fields

import torch
import torch.distributed as dist

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE_PATH, ".cache")
SFT_REPO = "open-r1/OpenR1-Math-220k"  # "default" split: data/train-*.parquet
AIME24_REPO = "HuggingFaceH4/aime_2024"  # 30 problems: data/train-00000-of-00001.parquet
THINK = "<think>\n"
END = "<|im_end|>"  # end of the assistant turn (Qwen3 chat template)


@dataclass
class SFTConf:
    name: str = "sft_openr1"  # run name: checkpoint dir, metrics file, wandb run
    model_id: str = "Qwen/Qwen3-1.7B-Base"
    data_path: str = os.path.join(CACHE, "sft", "openr1_math.jsonl")
    # prepare
    max_len: int = 8192  # prompt + response tokens (the RL runs: max_model_len 10,240)
    ngram: int = 12  # decontamination: shared word n-grams with a benchmark problem
    max_rep: float = 1.0  # drop traces with more repeated word 10-grams (share; 1: keep all)
    max_wait: int = 0  # drop traces with more "Wait" words (self-checks; 0: keep all)
    # train
    n_samples: int = 16000  # first n of the shuffled prepared file (0: all)
    epochs: int = 2
    max_steps: int = 0  # > 0: stop after this many optimizer steps (smoke test)
    lr: float = 1e-5
    warmup_frac: float = 0.03  # linear warmup, then cosine to min_lr_frac * lr
    min_lr_frac: float = 0.1
    batch_tokens: int = 131072  # tokens per optimizer step (~32 samples of ~4k)
    microbatch_tokens: int = 8192  # packed tokens per forward / backward (OOM above ~12k)
    max_grad_norm: float = 1.0
    seed: int = 2026
    wandb_project: str | None = "scratch-rl"  # None: metrics file only
    # checkpoints (module docstring: Outputs)
    save_every: int = 100  # optimizer steps (~5 per epoch at 16k samples)
    save_dir: str = "checkpoints/sft"  # weights + metrics
    resume_dir: str = "checkpoints/sft_resume"  # optimizer state (~20 GB)
    resume: int = 0  # 1: continue from <resume_dir>/<name>/state.pt
    # eval (vLLM offline)
    eval_max_tokens: int = 8192
    eval_n: int = 0  # first n questions of the benchmark (0: all)
    vllm_util: float = 0.85
    eval_temperature: float = 0.0  # 0: greedy (small reasoning models can loop; R1/Qwen3 use 0.6)
    eval_top_p: float = 1.0


# ---------------------------------------------------------------- prepare (data)


def download(repo: str, pattern: str) -> list[str]:
    """Parquet files of a HF dataset repo (HF cache), sorted."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo, repo_type="dataset", allow_patterns=[pattern])
    paths = []
    for dirpath, _, names in os.walk(root):
        paths += [os.path.join(dirpath, n) for n in names if n.endswith(".parquet")]
    return sorted(paths)


def read_parquet(paths: list[str], columns: list[str]) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for path in paths:
        rows += pq.read_table(path, columns=columns).to_pylist()
    return rows


def benchmark_problems() -> list[str]:
    """MATH500 (data/math/test.jsonl) + AIME24 problems: the decontamination set."""
    with open(os.path.join(BASE_PATH, "..", "data", "math", "test.jsonl")) as f:
        problems = [json.loads(line)["question"] for line in f]
    aime = read_parquet(download(AIME24_REPO, "data/*.parquet"), ["problem"])
    return problems + [r["problem"] for r in aime]


def words(text: str) -> list[str]:
    """Lowercase alphanumeric runs: LaTeX and spacing differences do not matter."""
    return re.findall(r"[a-z0-9]+", text.lower())


class Decontaminator:
    """A problem is contaminated if it shares a word n-gram with a benchmark problem, or (for
    a benchmark problem shorter than n words) contains all of its words in order."""

    def __init__(self, problems: list[str], n: int):
        self.n = n
        self.ngrams: set[tuple[str, ...]] = set()
        self.short: list[str] = []
        for p in problems:
            w = words(p)
            if len(w) < n:
                self.short.append(" " + " ".join(w) + " ")
            self.ngrams.update(tuple(w[i : i + n]) for i in range(len(w) - n + 1))

    def __call__(self, problem: str) -> bool:
        w = words(problem)
        if any(tuple(w[i : i + self.n]) in self.ngrams for i in range(len(w) - self.n + 1)):
            return True
        text = " " + " ".join(w) + " "
        return any(s in text for s in self.short)


def best_trace(row: dict) -> str | None:
    """The shortest trace that is correct (math-verify), complete, closes </think> and has a
    \\boxed{} answer after it. None if there is none."""
    ok = row["correctness_math_verify"] or []
    complete = row["is_reasoning_complete"] or []
    traces = [
        g
        for g, c, r in zip(row["generations"], ok, complete)
        if c and r and g.startswith(THINK) and "</think>" in g
        and "\\boxed" in g.rpartition("</think>")[2]
    ]
    return min(traces, key=len) if traces else None


@functools.cache
def think_template() -> str:
    with open(os.path.join(BASE_PATH, "prompts", "think.prompt")) as f:
        return f.read()


def make_prompt(tokenizer, question: str) -> str:
    """The RL think prompt (sampler.py: Sampler._format with prompt="think")."""
    text = think_template().format(question=question)
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return chat + THINK


def repeated_ngrams(text: str, n: int = 10) -> float:
    """Share of the word n-grams of text that are a repeat of an earlier one."""
    w = text.split()
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / max(1, len(grams))


def prepare(conf: SFTConf) -> None:
    """Download, filter, decontaminate, shuffle -> conf.data_path (one JSON line per sample:
    question, answer, prompt, response, n_prompt, n_tokens, source, uuid)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(conf.model_id)
    columns = ["problem", "answer", "question_type", "source", "uuid", "generations",
               "correctness_math_verify", "is_reasoning_complete"]  # fmt: skip
    rows = read_parquet(download(SFT_REPO, "data/*.parquet"), columns)
    counts = {"rows": len(rows)}

    rows = [r for r in rows if r["question_type"] != "MCQ"]  # letter answers: not our grader
    counts["not MCQ"] = len(rows)
    rows = [(r, t) for r in rows if (t := best_trace(r)) is not None]
    counts["correct trace"] = len(rows)
    contaminated = Decontaminator(benchmark_problems(), conf.ngram)
    rows = [(r, t) for r, t in rows if not contaminated(r["problem"])]
    counts["decontaminated"] = len(rows)
    if conf.max_rep < 1 or conf.max_wait:
        rows = [(r, t) for r, t in rows if repeated_ngrams(t) <= conf.max_rep
                and (not conf.max_wait or len(re.findall(r"\bWait\b", t)) <= conf.max_wait)]  # fmt: skip
        counts["not repetitive"] = len(rows)

    samples = []
    prompts = [make_prompt(tokenizer, r["problem"]) for r, _ in rows]
    responses = [t[len(THINK) :] + END for _, t in rows]
    n_prompt = [len(x) for x in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    n_response = [len(x) for x in tokenizer(responses, add_special_tokens=False)["input_ids"]]
    for (r, _), p, s, n_p, n_r in zip(rows, prompts, responses, n_prompt, n_response):
        if n_p + n_r <= conf.max_len:
            samples.append(dict(question=r["problem"], answer=r["answer"], prompt=p,
                                response=s, n_prompt=n_p, n_tokens=n_p + n_r,
                                source=r["source"], uuid=r["uuid"]))  # fmt: skip
    counts[f"<= {conf.max_len} tokens"] = len(samples)

    random.Random(conf.seed).shuffle(samples)
    os.makedirs(os.path.dirname(conf.data_path), exist_ok=True)
    with open(conf.data_path, "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in samples)
    lengths = sorted(s["n_tokens"] for s in samples)
    pct = {q: lengths[int(q / 100 * (len(lengths) - 1))] for q in (10, 50, 90, 99)}
    stats = dict(kept=counts, mean_tokens=sum(lengths) / len(lengths), percentiles=pct)
    with open(conf.data_path + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"kept per filter: {counts}")
    print(f"tokens per sample: mean {sum(lengths) / len(lengths):.0f}, percentiles {pct}")
    print(f"wrote {len(samples)} samples to {conf.data_path}")


# ---------------------------------------------------------------- train


@dataclass
class Microbatch:
    """Packed samples in one row (no padding). Per-token tensors are for the next-token
    targets: index t -> token t + 1 (as trainer.py's Microbatch)."""

    tokens: torch.Tensor  # (1, N)
    positions: torch.Tensor  # (1, N) restart at 0 for each sample (flash-attn varlen)
    mask: torch.Tensor  # (1, N-1) the target is a response token
    n_tokens: int  # response tokens (= mask.sum())


def tokenize(tokenizer, samples: list[dict]) -> list[tuple[list[int], int]]:
    """Per sample: (prompt + response token ids, number of prompt tokens)."""
    prompts = tokenizer([s["prompt"] for s in samples], add_special_tokens=False)["input_ids"]
    responses = tokenizer([s["response"] for s in samples], add_special_tokens=False)["input_ids"]
    return [(p + r, len(p)) for p, r in zip(prompts, responses)]


def pack(seqs: list[tuple[list[int], int]]) -> Microbatch:
    tokens, positions, mask = [], [], []
    for ids, n_prompt in seqs:
        tokens += ids
        positions += range(len(ids))
        mask += [False] * n_prompt + [True] * (len(ids) - n_prompt)
    # Next-token targets: drop the first token. At a boundary the target is the next
    # sample's first (prompt) token: masked.
    return Microbatch(
        tokens=torch.tensor([tokens]),
        positions=torch.tensor([positions]),
        mask=torch.tensor([mask[1:]]),
        n_tokens=sum(m for m in mask[1:]),
    )


def make_steps(
    seqs: list[tuple[list[int], int]], conf: SFTConf, epoch: int
) -> list[list[Microbatch]]:
    """One epoch: shuffle (seed + epoch), then fill microbatches of <= microbatch_tokens in
    order, and optimizer steps of ~batch_tokens. Same result on every rank."""
    order = list(range(len(seqs)))
    random.Random(conf.seed + epoch).shuffle(order)
    steps, step, current, n_mb, n_step = [], [], [], 0, 0
    for i in order:
        n = len(seqs[i][0])
        if current and n_mb + n > conf.microbatch_tokens:
            step.append(pack(current))
            current, n_mb = [], 0
            if n_step >= conf.batch_tokens:
                steps.append(step)
                step, n_step = [], 0
        current.append(seqs[i])
        n_mb += n
        n_step += n
    step.append(pack(current))
    steps.append(step)  # last step: smaller
    return steps


def lr_at(step: int, n_steps: int, conf: SFTConf) -> float:
    warmup = max(1, int(conf.warmup_frac * n_steps))
    if step < warmup:
        return conf.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, n_steps - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return conf.lr * (conf.min_lr_frac + (1 - conf.min_lr_frac) * cosine)


def train_step(model, optimizer, step: list[Microbatch], conf: SFTConf) -> dict:
    """One optimizer step. This rank runs microbatches rank, rank + world, ...; the loss is
    the sum of the response-token NLLs / the response tokens of the whole step, so the
    sum of the gradients over ranks = the gradient of the step's token-mean loss."""
    from utils.rl_utils import chunked_log_probs

    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    device = next(model.parameters()).device
    total_tokens = sum(mb.n_tokens for mb in step)
    nll_sum = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=False)  # grads exist on every rank: the all-reduce
    for mb in step[rank::world]:
        tokens, positions = mb.tokens.to(device), mb.positions.to(device)
        mask = mb.mask.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logp = chunked_log_probs(model, tokens, positions)  # (1, N-1), fp32
        nll = -(logp * mask).sum()
        (nll / total_tokens).backward()
        nll_sum += nll.detach()
        del logp, nll

    if world > 1:
        for p in model.parameters():
            dist.all_reduce(p.grad)
        dist.all_reduce(nll_sum)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), conf.max_grad_norm)
    optimizer.step()
    return {"loss": nll_sum.item() / total_tokens, "grad_norm": grad_norm.item(),
            "tokens": sum(mb.tokens.numel() for mb in step), "response_tokens": total_tokens}  # fmt: skip


def to_cpu(obj):
    """A CPU copy of the tensors in a nested state (dicts, lists): training goes on with the
    GPU tensors while a thread writes the copy."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def save_weights(model, tokenizer, state: dict, path: str, meta: dict) -> None:
    """HF checkpoint in bf16 (the RL trainer loads it in fp32, vLLM in bf16) + sft_meta.json,
    from a CPU copy of the weights (state). The generation config stops at <|im_end|> (the
    Base model's EOS is <|endoftext|> only). Written to path.tmp, then renamed; then latest."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, state_dict={k: v.to(torch.bfloat16) for k, v in state.items()})
    with open(os.path.join(tmp, "config.json")) as f:
        config = json.load(f)
    config["dtype"] = "bfloat16"  # vLLM "auto" dtype reads it (the live model is fp32)
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    generation = copy.deepcopy(model.generation_config)
    generation.eos_token_id = [tokenizer.convert_tokens_to_ids(END), tokenizer.eos_token_id]
    generation.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    with open(os.path.join(tmp, "sft_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
    with open(os.path.join(os.path.dirname(path), "latest"), "w") as f:
        f.write(os.path.basename(path) + "\n")
    print(f"checkpoint: {path}")


def save_resume(state: dict, path: str) -> None:
    """CPU copy of the fp32 weights + AdamW state + the next step (the data order is a function
    of the seed and the epoch, so the step is enough to continue). path.tmp, then renamed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"resume state: {path} (next step {state['step']})")


class BackgroundSaver:
    """Async checkpointing: a thread writes the CPU copies (~1-3 min for ~24 GB on network storage),
    so training only waits for the copy (seconds). One save at a time: the next save and the
    end of training wait for it; an error in the thread is raised there."""

    def __init__(self):
        self.thread: threading.Thread | None = None
        self.error: BaseException | None = None

    def submit(self, fn, *args) -> None:
        self.wait()

        def run():
            try:
                fn(*args)
            except BaseException as e:  # noqa: BLE001 - raised in wait()
                self.error = e

        self.thread = threading.Thread(target=run, name="checkpoint")
        self.thread.start()

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            error, self.error = self.error, None
            raise error


def run_info(conf: SFTConf) -> dict:
    """What reproduces the run: conf, git commit (+ dirty), data sha256, prepare stats."""
    import hashlib
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=BASE_PATH, capture_output=True, text=True).stdout.strip()

    sha = hashlib.sha256()
    with open(conf.data_path, "rb") as f:
        while block := f.read(1 << 24):
            sha.update(block)
    stats_path = conf.data_path + ".stats.json"
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else None
    return dict(conf=asdict(conf), git_commit=git("rev-parse", "HEAD"),
                git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                data_sha256=sha.hexdigest(), data_stats=stats)  # fmt: skip


def train(conf: SFTConf) -> None:
    from trainer import get_model_and_tokenizer

    distributed = "RANK" in os.environ  # torchrun
    rank = 0
    if distributed:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(conf.seed)

    model, tokenizer = get_model_and_tokenizer(conf.model_id, device)
    with open(conf.data_path) as f:
        samples = [json.loads(line) for line in f]
    samples = samples[: conf.n_samples or None]
    seqs = tokenize(tokenizer, samples)
    epochs = [make_steps(seqs, conf, e) for e in range(conf.epochs)]
    n_steps = sum(len(e) for e in epochs)
    if conf.max_steps:
        n_steps = min(n_steps, conf.max_steps)

    for p in model.parameters():  # a rank without microbatches in a step: zero grads
        p.grad = torch.zeros_like(p)
    optimizer = torch.optim.AdamW(model.parameters(), lr=conf.lr, betas=(0.9, 0.95),
                                  weight_decay=0.0)  # fmt: skip
    out_dir = os.path.join(conf.save_dir, conf.name)
    resume_path = os.path.join(conf.resume_dir, conf.name, "state.pt")
    start = 0
    if conf.resume:
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
        print(f"resumed from {resume_path}: step {start}")
    elif os.path.exists(os.path.join(out_dir, "latest")):  # every rank: no hang
        raise SystemExit(f"{out_dir} has checkpoints: --resume 1, or a new --name")

    log, info = None, None
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        info = run_info(conf)
        with open(os.path.join(out_dir, "run.json"), "w") as f:
            json.dump(info, f, indent=1)
        n_tok = sum(len(ids) for ids, _ in seqs)
        print(f"{len(seqs)} samples, {n_tok / 1e6:.1f}M tokens per epoch, {n_steps} steps")
        suffix = f"_resume{start}" if start else ""
        log = Log(os.path.join(CACHE, f"metrics_{conf.name}{suffix}.jsonl"), conf,
                  mirror=os.path.join(out_dir, f"metrics{suffix}.jsonl"))  # fmt: skip

    saver = BackgroundSaver()  # rank 0
    try:
        _train_loop(conf, model, tokenizer, optimizer, epochs, n_steps, start, rank, log, info,
                    saver, out_dir, resume_path)  # fmt: skip
    finally:
        saver.wait()  # finish the save in progress (also after an error)
    if log is not None:
        log.close()
    if distributed:
        dist.destroy_process_group()


def _train_loop(conf, model, tokenizer, optimizer, epochs, n_steps, start, rank, log, info,
                saver, out_dir, resume_path) -> None:  # fmt: skip
    distributed = dist.is_initialized()
    begin, step_i, n_tokens = time.perf_counter(), 0, 0
    for epoch, steps in enumerate(epochs):
        for i, step in enumerate(steps):
            if step_i >= n_steps:
                break
            if step_i < start:  # resume: skip the steps done (same order)
                step_i += 1
                continue
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step_i, n_steps, conf)
            t = time.perf_counter()
            stats = train_step(model, optimizer, step, conf)
            n_tokens += stats["tokens"]
            step_i += 1
            if log is not None:
                elapsed = time.perf_counter() - begin
                log.write(dict(type="train", step=step_i, epoch=epoch, lr=group["lr"],
                               step_s=time.perf_counter() - t, time=elapsed,
                               tok_per_s=n_tokens / elapsed, **stats))  # fmt: skip

            # Checkpoint: every save_every steps, at the end of each epoch, at the last step
            if step_i % conf.save_every == 0 or i + 1 == len(steps) or step_i == n_steps:
                if rank == 0:
                    t = time.perf_counter()
                    saver.wait()  # the previous save is on disk
                    meta = dict(step=step_i, epoch=epoch + (i + 1) / len(steps), n_steps=n_steps,
                                loss=stats["loss"], git_commit=info["git_commit"],
                                data_sha256=info["data_sha256"])  # fmt: skip
                    state = to_cpu({"model": model.state_dict(),
                                    "optimizer": optimizer.state_dict(), "step": step_i})  # fmt: skip
                    path = os.path.join(out_dir, f"step_{step_i:05d}")
                    saver.submit(lambda s=state, p=path, m=meta: (
                        save_weights(model, tokenizer, s["model"], p, m),
                        save_resume(s, resume_path)))  # fmt: skip
                    log.mirror_now()
                    print(f"save at step {step_i}: training waited {time.perf_counter() - t:.1f} s")
                if distributed:
                    dist.barrier()  # rank 0 copies the state; the others wait


class Log:
    """One JSON line per record (as trainer.py's MetricsLogger) + wandb scalars."""

    def __init__(self, path: str, conf: SFTConf | dict, name: str | None = None,
                 mirror: str | None = None):  # fmt: skip
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.mirror = mirror  # a mirrored copy of the file in save_dir, every 10 records + close
        self.n_records = 0
        config = asdict(conf) if isinstance(conf, SFTConf) else conf
        self.file = open(path, "w")  # noqa: SIM115 - open for the whole run
        self.path = path
        self.wandb = None
        if config.get("wandb_project"):
            import wandb

            self.wandb = wandb
            wandb.init(project=config["wandb_project"], name=name or config["name"], config=config)
        self.write({"type": "conf", **config})

    def write(self, record: dict) -> None:
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()
        self.n_records += 1
        if self.n_records % 10 == 0:
            self.mirror_now()
        if record["type"] == "train":
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                           for k, v in record.items() if k != "type"))  # fmt: skip
        if self.wandb is not None and record["type"] != "conf":
            prefix = record["type"]
            data = {f"{prefix}/{k}": v for k, v in record.items() if isinstance(v, (int, float))}
            self.wandb.log(data, step=record.get("step"))

    def mirror_now(self) -> None:
        if self.mirror is not None:
            os.makedirs(os.path.dirname(self.mirror), exist_ok=True)
            shutil.copyfile(self.path, self.mirror)

    def close(self) -> None:
        self.file.close()
        self.mirror_now()
        if self.wandb is not None:
            self.wandb.finish()
        print(f"metrics: {self.path}")


# ---------------------------------------------------------------- eval


def load_bench(bench: str) -> list[dict]:
    """question / answer pairs: math500 (data/math/test.jsonl) or aime24."""
    if bench == "math500":
        with open(os.path.join(BASE_PATH, "..", "data", "math", "test.jsonl")) as f:
            return [json.loads(line) for line in f]
    rows = read_parquet(download(AIME24_REPO, "data/*.parquet"), ["problem", "answer"])
    return [{"question": r["problem"], "answer": str(r["answer"])} for r in rows]


def grade_all(responses: list[str], answers: list[str], timeout: int = 10) -> list[dict]:
    """Both graders per response, in a child process with a hard timeout (as
    Sampler.grade: sympy can hang in C code). boxed: last \\boxed{} anywhere (RL "think");
    strict: only after </think> (RL "think_strict")."""
    from sampler import start_grade_pool, think_reward_fn
    from utils.drgrpo_grader import question_only_reward_fn

    pool = start_grade_pool(think_reward_fn)  # its start does not count in the timeout
    results = []
    for text, answer in zip(responses, answers):
        row = {}
        for key, fn in (("boxed", question_only_reward_fn), ("strict", think_reward_fn)):
            try:
                row[key] = pool.apply_async(fn, (text, answer), {"fast": False}).get(timeout)["reward"]
            except mp.TimeoutError:
                pool.terminate()
                pool = start_grade_pool(think_reward_fn)
                row[key] = 0.0
        results.append(row)
    pool.terminate()
    return results


def evaluate(model: str, bench: str, conf: SFTConf, n_log: int = 16) -> dict:
    """One answer per question (greedy by default), max eval_max_tokens. Accuracy with both graders,
    share of answers that close </think>, mean length, share cut at the cap."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model)
    qas = load_bench(bench)[: conf.eval_n or None]
    prompts = [make_prompt(tokenizer, qa["question"]) for qa in qas]
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=conf.vllm_util, seed=conf.seed,
              max_model_len=conf.eval_max_tokens + 2048)  # fmt: skip
    stop = [tokenizer.convert_tokens_to_ids(END), tokenizer.eos_token_id]  # also for the Base
    params = SamplingParams(temperature=conf.eval_temperature, top_p=conf.eval_top_p,
                            max_tokens=conf.eval_max_tokens, stop_token_ids=stop)  # fmt: skip
    t = time.perf_counter()
    outputs = [o.outputs[0] for o in llm.generate(prompts, params)]
    gen_s = time.perf_counter() - t
    texts = [o.text for o in outputs]
    grades = grade_all(texts, [qa["answer"] for qa in qas])
    lengths = [len(o.token_ids) for o in outputs]

    n = len(qas)
    result = dict(
        type="eval", model=model, bench=bench, n=n,
        acc_boxed=sum(g["boxed"] for g in grades) / n,
        acc_strict=sum(g["strict"] for g in grades) / n,
        close_think=sum("</think>" in x for x in texts) / n,
        mean_len=sum(lengths) / n,
        cut=sum(n_ >= conf.eval_max_tokens for n_ in lengths) / n,
        gen_s=gen_s,
    )  # fmt: skip
    answers = [dict(question=qa["question"], answer=qa["answer"], response=x, **g)
               for qa, x, g in zip(qas, texts, grades)][:n_log]  # fmt: skip
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()})
    return result | {"answers": answers}


# ---------------------------------------------------------------- CLI


def parse() -> tuple[str, SFTConf, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("prepare", "train", "eval"))
    parser.add_argument("--model", help="eval: checkpoint dir or HF model id")
    parser.add_argument("--bench", default="math500", choices=("math500", "aime24"))
    for f in fields(SFTConf):  # every SFTConf field: --<name> <value>
        kind = float if f.type == "float" else int if f.type == "int" else str
        parser.add_argument(f"--{f.name}", type=kind, default=f.default)
    args = parser.parse_args()
    conf = SFTConf(**{f.name: getattr(args, f.name) for f in fields(SFTConf)})
    if conf.wandb_project in ("", "none", "None"):
        conf.wandb_project = None
    return args.command, conf, args


if __name__ == "__main__":
    command, conf, args = parse()
    if command == "prepare":
        prepare(conf)
    elif command == "train":
        train(conf)
    else:
        model = args.model
        if model is None:  # the latest checkpoint of the run
            out_dir = os.path.join(conf.save_dir, conf.name)
            with open(os.path.join(out_dir, "latest")) as f:
                model = os.path.join(out_dir, f.read().strip())
        result = evaluate(model, args.bench, conf)
        tag = f"eval_{conf.name}_{os.path.basename(model.rstrip('/'))}_{args.bench}"
        if conf.eval_temperature > 0:
            tag += f"_t{conf.eval_temperature}_p{conf.eval_top_p}"
        if conf.eval_max_tokens != SFTConf.eval_max_tokens:
            tag += f"_{conf.eval_max_tokens // 1024}k"
        log = Log(os.path.join(CACHE, f"{tag}.jsonl"),
                  asdict(conf) | {"model": model, "bench": args.bench}, name=tag,
                  mirror=os.path.join(conf.save_dir, "evals", f"{tag}.jsonl"))  # fmt: skip
        log.write(result)
        log.close()
