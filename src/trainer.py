from __future__ import annotations

import json
import os
import time
from dataclasses import InitVar, asdict, dataclass, field
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from utils.rl_utils import (
    areal_loss,
    chunked_log_probs,
    clipped_tokens,
    gspo_clipped_tokens,
    gspo_loss,
    pg_loss,
    pipeline_rl_loss,
    rloo_advantage,
    zero_variance_groups,
)

LOSSES = ("ppo", "gspo", "tis", "pg")

if TYPE_CHECKING:
    from sampler import Sample
    from utils.torch_server import TorchWeightSync
    from utils.vllm_utils import VLLMWeightSync


@dataclass
class TrainerConf:
    # --- Shared with the sampler ---
    group_size: int
    batch_groups: int
    max_ahead: int
    max_tokens: int
    # --- Trainer only ---

    loss: str = "ppo"  # ppo (AReaL), gspo, tis (PipelineRL), pg (no correction)
    std_normalize: bool = True  # advantage / group std (False: Dr. GRPO)
    lr: float = 3e-6

    microbatch_tokens: int = 16384  # packed tokens per fwd/bwd
    n_minibatches: int = 1  # optimizer steps per batch
    filter_groups: bool = False  # drop groups with equal rewards (DAPO)
    c_clip: float = 4.0  # IS truncation
    decoupled: bool = True  # ppo, gspo. False: naive (clip on pi_theta / pi_behav)
    eps_low: float = 0.2  # PPO clip
    eps_high: float = 0.28
    max_grad_norm: float = 1.0  # gradient clipping
    # bf16 autocast in the train step; None enables it on CUDA only (MPS bf16 corrupts gradients; see docs/DESIGN.md).
    autocast: bool | None = None

    # Always enable autocast with cuda
    def __post_init__(self) -> None:
        if self.autocast is None:
            self.autocast = torch.cuda.is_available()


# HF model in fp32 (bf16 autocast in the train step on CUDA). Packed batches: flash-attn on CUDA
# (varlen kernel; pip install flash-attn), sdpa elsewhere (block-diagonal mask).
def get_model_and_tokenizer(
    model_id_or_dir: str, device: str
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    attn = "flash_attention_2" if device.startswith("cuda") else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir, dtype=torch.float32, attn_implementation=attn
    )
    model = model.to(device)  # type: ignore
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer


@dataclass
class Microbatch:
    """Packed samples: one row, the samples one after the other (no padding).
    Per-token tensors are for the next-token targets: index t -> token t + 1."""

    tokens: torch.Tensor  # (1, N)
    positions: torch.Tensor  # (1, N) (HF finds boundaries)
    behav_logp: torch.Tensor  # (1, N-1) pi_behav, 0 on the prompts
    mask: torch.Tensor  # (1, N-1) the target is a response token
    advantages: torch.Tensor  # (1, N-1) the sample's advantage, on each of its tokens
    seq_ids: torch.Tensor  # (1, N-1) the sample of each token, 0 .. n_seqs - 1 (gspo)
    n_seqs: int
    n_tokens: int  # response tokens (= mask.sum(), without a GPU sync)
    minibatch: int  # the optimizer step it belongs to
    prox_logp: torch.Tensor | None = None  # pi_prox, if computed before the first step


def _pack(
    samples: list[Sample], advantages: list[float], minibatch: int, device: torch.device
) -> Microbatch:

    tokens, positions, behav_logp, mask, adv, seq_ids = [], [], [], [], [], []

    for i, (s, a) in enumerate(zip(samples, advantages)):
        n_prompt, n_response = len(s.prompt_ids), len(s.token_ids)
        tokens += s.prompt_ids + s.token_ids
        positions += range(n_prompt + n_response)
        behav_logp += [0.0] * n_prompt + s.logprobs
        mask += [False] * n_prompt + [True] * n_response
        adv += [a] * (n_prompt + n_response)
        seq_ids += [i] * (n_prompt + n_response)

    # Next-token targets: drop the first token. At a boundary, the target is the next
    # sample's first prompt token: masked.
    return Microbatch(
        tokens=torch.tensor([tokens], device=device),
        positions=torch.tensor([positions], device=device),
        behav_logp=torch.tensor([behav_logp[1:]], device=device),
        mask=torch.tensor([mask[1:]], device=device),
        advantages=torch.tensor([adv[1:]], device=device),
        seq_ids=torch.tensor([seq_ids[1:]], device=device),
        n_seqs=len(samples),
        n_tokens=sum(len(s.token_ids) for s in samples),
        minibatch=minibatch,
    )


@dataclass
class TrainMetrics:
    rewards: InitVar[torch.Tensor]  # (B,)
    log_w: InitVar[
        torch.Tensor
    ]  # log(pi_before / pi_behav) per response token (empty: skipped)
    clipped: InitVar[torch.Tensor]  # per response token: stopped by the PPO clip
    entropies: InitVar[torch.Tensor]  # per response token: entropy of the policy
    max_tokens: InitVar[int]
    group_size: InitVar[int]
    step: int
    time: float  # s since the start
    loss: float | None  # None: skipped
    grad_norm: float | None
    lengths: list[int]  # response tokens per sample
    staleness: list[int]  # per group: version at use - version at submit
    updates_spanned: list[int]  # per group: weight updates during its request
    grade_s: list[float]  # per group: grading time (s) in the sampler
    n_dropped: int  # groups older than max_ahead
    n_filtered: int  # groups with equal rewards (filter_groups)
    tok_per_s: float
    # Phase times (s). wait: for the groups; train: _step; sync: weight sync
    # (vLLM: pause + NCCL send + resume; torch: broadcast).
    wait_s: float
    train_s: float
    sync_s: float
    reward: float = field(init=False)
    skipped: bool = field(init=False)  # no reward variation: no update
    response_len: float = field(init=False)
    truncated: float = field(init=False)  # share of responses cut at max_tokens
    zero_std_frac: float = field(
        init=False
    )  # share of groups with equal rewards (no signal)

    # Train-rollout mismatch |log_w|: mean (flat on GPUs = sync OK), worst token, share > 1 nat
    logp_diff: float | None = field(init=False, default=None)
    logp_diff_max: float | None = field(init=False, default=None)
    logp_diff_frac: float | None = field(init=False, default=None)
    ess: float | None = field(init=False, default=None)  # of w = pi_before / pi_behav
    clip_frac: float | None = field(init=False, default=None)
    entropy: float | None = field(init=False, default=None)  # mean over response tokens
    type: str = "train"

    def __post_init__(
        self,
        rewards: torch.Tensor,
        log_w: torch.Tensor,
        clipped: torch.Tensor,
        entropies: torch.Tensor,
        max_tokens: int,
        group_size: int,
    ) -> None:
        self.reward = rewards.mean().item()
        self.zero_std_frac = (
            zero_variance_groups(rewards, group_size).float().mean().item()
        )
        self.skipped = log_w.numel() == 0
        self.response_len = sum(self.lengths) / len(self.lengths)
        self.truncated = sum(n >= max_tokens for n in self.lengths) / len(self.lengths)
        if self.skipped:
            return

        diff = log_w.abs()
        self.logp_diff = diff.mean().item()
        self.logp_diff_max = diff.max().item()
        self.logp_diff_frac = (diff > 1.0).float().mean().item()
        # Normalized ESS = (sum w)^2 / (N sum w^2), in (0, 1]; 1 = on-policy
        w = log_w.exp()
        self.ess = (w.sum() ** 2 / (w.numel() * (w**2).sum())).item()
        self.clip_frac = clipped.float().mean().item()
        self.entropy = entropies.mean().item()

    def __str__(self) -> str:
        train = "skipped"
        if not self.skipped:
            train = (
                f"loss {self.loss:.4f}, grad {self.grad_norm:.3g}, "
                f"logp_diff {self.logp_diff:.3f} (max {self.logp_diff_max:.1f}, "
                f">1: {self.logp_diff_frac:.4f}), ess {self.ess:.3f}, clip {self.clip_frac:.3f}, "
                f"entropy {self.entropy:.3f}"
            )
        return (
            f"TRAINER step {self.step}: staleness {max(self.staleness)}, "
            f"dropped {self.n_dropped}, filtered {self.n_filtered}, "
            f"{self.tok_per_s:.0f} tok/s, len {self.response_len:.0f} "
            f"(cut {self.truncated:.2f}), reward {self.reward:.2f}, {train}, "
            f"wait/train/sync {self.wait_s:.1f}/{self.train_s:.1f}/{self.sync_s:.1f}s, "
            f"grade {sum(self.grade_s):.1f}s"
        )


@dataclass
class EvalMetrics:
    step: int  # train steps done before this eval
    time: float
    accuracy: float
    format_rate: float
    eval_s: float
    answers: list[dict]
    type: str = "eval"


class MetricsLogger:
    """AI-generated

    One JSON line per record in out_path = the raw data.
    With a wandb project: also wandb (scalars, lists as histograms, answers as a table).
    """

    def __init__(self, out_path: str, run_conf: dict, wandb_project: str | None = None):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self.out_path = out_path
        self.file = open(out_path, "w")  # noqa: SIM115 - open for the whole run
        self.wandb = None
        if wandb_project is not None:
            import wandb  # only when used

            self.wandb = wandb
            wandb.init(project=wandb_project, name=Path(out_path).stem, config=run_conf)
        self._write({"type": "conf", **run_conf})

    def _write(self, record: dict) -> None:
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def log(self, metrics: TrainMetrics | EvalMetrics) -> None:
        record = asdict(metrics)
        self._write(record)
        if self.wandb is None:
            return

        # train/loss, eval/accuracy, ...; x-axis: the train step
        prefix, step = record.pop("type"), record.pop("step")
        data = {}
        for key, value in record.items():
            if isinstance(value, (int, float)):
                data[f"{prefix}/{key}"] = value
            elif key == "answers" and value:
                rows = [list(a.values()) for a in value]
                data[f"{prefix}/answers"] = self.wandb.Table(
                    columns=list(value[0]), data=rows
                )
            elif isinstance(value, list) and value:
                data[f"{prefix}/{key}"] = self.wandb.Histogram(value)
        self.wandb.log(data, step=step)

    def close(self) -> None:
        self.file.close()
        if self.wandb is not None:
            self.wandb.finish()
        print(f"Metrics: {self.out_path}")


# Train step = collect a batch from the queue  + train + sync weights
class Trainer:
    def __init__(
        self,
        conf: TrainerConf,
        model: PreTrainedModel,
        weight_sync: VLLMWeightSync | TorchWeightSync,
        logger: MetricsLogger,
        policy_version: Synchronized,  # optimizer steps; weight_sync.sync adds 1
        n_submitted: Synchronized,  # the sampler's gate (the trainer frees dropped groups)
    ):
        self.conf = conf
        self.model = model
        self.weight_sync = weight_sync
        self.logger = logger
        self.policy_version = policy_version
        self.n_submitted = n_submitted
        assert conf.loss in LOSSES, conf.loss

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=conf.lr, betas=(0.9, 0.95), weight_decay=0.0
        )

        self.begin = time.perf_counter()
        self.n_tokens = 0

    # Collect data, param updates, sync weights, compute metrics
    def step(self, step: int, async_queue: ProcessQueue, stop_event: Event) -> bool:
        t_start = time.perf_counter()

        # 1. Consume batch_groups groups
        batch, n_dropped, n_filtered = self._collect_batch(
            step, async_queue, stop_event
        )
        if stop_event.is_set():  # the sampler failed
            return False
        samples = [s for _, group in batch for s in group]

        # 2. Train, then sync the weights (policy version + 1)
        t_train = time.perf_counter()
        stats = self._train_step(samples)
        t_sync = time.perf_counter()

        # 3. Sync weights
        self.weight_sync.sync(self.policy_version)
        t_end = time.perf_counter()

        # 4. Metrics
        self.n_tokens += sum(len(s.token_ids) for s in samples)
        metrics = TrainMetrics(
            **stats,
            max_tokens=self.conf.max_tokens,
            group_size=self.conf.group_size,
            step=step,
            time=t_end - self.begin,
            staleness=[step - version for version, _ in batch],
            updates_spanned=[group[0].updates_spanned for _, group in batch],
            grade_s=[sum(s.grade_s for s in group) for _, group in batch],
            n_dropped=n_dropped,
            n_filtered=n_filtered,
            tok_per_s=self.n_tokens / (t_end - self.begin),
            wait_s=t_train - t_start,
            train_s=t_sync - t_train,
            sync_s=t_end - t_sync,
        )
        self.logger.log(metrics)
        print(metrics)
        return True

    # Batch_groups groups from the queue (drops groups too old + those with equal rewards)
    def _collect_batch(
        self, step: int, async_queue: ProcessQueue, stop_event: Event
    ) -> tuple[list[tuple[int, list[Sample]]], int, int]:

        # Setup
        conf = self.conf
        batch = []
        n_dropped = 0
        n_filtered = 0
        # Safety cap (at most 5x groups drawn per step) so dynamic filtering cannot stall
        # indefinitely when most prompts have zero reward variance.
        max_filtered = 4 * conf.batch_groups

        # Repeat until we have enough samples
        while len(batch) < conf.batch_groups and not stop_event.is_set():

            try:
                version, group = async_queue.get(timeout=1.0)
            except Empty:
                continue

            # Check staleness
            # NOTE: The sampler's gate is an estimate: groups finish out of order -> can arrive later than planned.
            if step - version > conf.max_ahead:
                with self.n_submitted.get_lock():
                    self.n_submitted.value -= 1  # free its slot: the gate stays exact
                n_dropped += 1
                continue

            rewards = torch.tensor([s.reward for s in group])

            # Check zero variance (DAPO)
            if (
                conf.filter_groups
                and n_filtered < max_filtered
                and zero_variance_groups(rewards, len(group)).item()
            ):

                # free its slot: the sampler sends a new group
                with self.n_submitted.get_lock():
                    self.n_submitted.value -= 1

                n_filtered += 1
                continue

            batch.append((version, group))
        return batch, n_dropped, n_filtered

    # Creates microbatches (up to microbatch_tokens tokens each): whole groups, one optimizer step each
    def _pack_microbatches(
        self, samples: list[Sample], advantages: list[float], device: torch.device
    ) -> list[Microbatch]:

        # NOTE: AI-generated function
        # TODO: FFD as AReaL (sort by length, first fit: fuller microbatches);
        # with FSDP2, the same number of microbatches on every rank.

        conf = self.conf
        per_minibatch = len(samples) // conf.n_minibatches
        assert per_minibatch * conf.n_minibatches == len(samples)
        assert per_minibatch % conf.group_size == 0

        microbatches = []
        start, n = 0, 0  # current microbatch: samples[start:i], n tokens
        for i, s in enumerate(samples):
            length = len(s.prompt_ids) + len(s.token_ids)
            new_minibatch = i % per_minibatch == 0
            if i > start and (new_minibatch or n + length > conf.microbatch_tokens):
                minibatch = start // per_minibatch
                microbatches.append(
                    _pack(samples[start:i], advantages[start:i], minibatch, device)
                )
                start, n = i, 0
            n += length
        minibatch = start // per_minibatch
        microbatches.append(
            _pack(samples[start:], advantages[start:], minibatch, device)
        )
        return microbatches

    # Pack microbatches and perform n_minibatches optimizer steps
    def _train_step(self, samples: list[Sample]) -> dict:

        # Setup
        conf = self.conf
        device = next(self.model.parameters()).device

        # Advantages: one per sample
        rewards = torch.tensor([s.reward for s in samples], device=device)  # (B,)
        advantages = rloo_advantage(
            rewards, conf.group_size, normalize_std=conf.std_normalize
        )  # (B, 1)
        outputs = {"rewards": rewards, "lengths": [len(s.token_ids) for s in samples]}

        # Skip update when all advantages are 0 (otherwise Adam momentum still moves weights)
        if not advantages.any().item():
            empty = torch.empty(0)
            return outputs | {
                "loss": None,
                "grad_norm": None,
                "log_w": empty,
                "clipped": empty,
                "entropies": empty,
            }

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        microbatches = self._pack_microbatches(
            samples, advantages.flatten().tolist(), device
        )

        # Per minibatch: response tokens and sequences, to weight microbatches later
        minibatch_tokens = [0] * conf.n_minibatches
        for mb in microbatches:
            minibatch_tokens[mb.minibatch] += mb.n_tokens
        minibatch_seqs = len(samples) // conf.n_minibatches

        # pi_prox: snapshot policy before multi-minibatch updates (1-step reuses pi_logp.detach())
        if conf.decoupled and conf.n_minibatches > 1:
            with (
                torch.no_grad(),
                torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=conf.autocast  # type: ignore
                ),
            ):
                for mb in microbatches:
                    mb.prox_logp = chunked_log_probs(  # type: ignore
                        self.model, mb.tokens, mb.positions
                    )

        # Accumulate gradients over microbatches, then one step per minibatch
        losses, grad_norms, log_w, clipped, entropies = [], [], [], [], []
        for i, mb in enumerate(microbatches):

            # Raw log-probs match vLLM because sampler uses T=1 with no top-k/top-p filters.
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=conf.autocast  # type: ignore
            ):

                # Head + fp32 log-softmax by chunks of tokens
                pi_logp, entropy = chunked_log_probs(
                    self.model, mb.tokens, mb.positions, return_entropy=True
                )

            # Loss
            if not conf.decoupled:
                prox = mb.behav_logp
            elif mb.prox_logp is None:
                prox = pi_logp.detach()
            else:
                prox = mb.prox_logp
            behav, adv, mask = mb.behav_logp, mb.advantages, mb.mask
            ppo_args = (conf.c_clip, conf.eps_low, conf.eps_high, mask)
            seqs = (mb.seq_ids, mb.n_seqs)
            if conf.loss == "ppo":
                loss = areal_loss(pi_logp, behav, prox, adv, *ppo_args)
                clip = clipped_tokens(pi_logp, prox, adv, conf.eps_low, conf.eps_high)
            elif conf.loss == "gspo":
                loss = gspo_loss(pi_logp, behav, prox, adv, *ppo_args, *seqs)
                clip = gspo_clipped_tokens(
                    pi_logp, prox, adv, conf.eps_low, conf.eps_high, mask, *seqs
                )
            elif conf.loss == "tis":
                loss = pipeline_rl_loss(pi_logp, behav, adv, conf.c_clip, mask)
                clip = torch.zeros_like(mask)  # no clip
            else:  # pg
                loss = pg_loss(pi_logp, adv, mask)
                clip = torch.zeros_like(mask)

            # Weight each microbatch (Token-level losses: by response tokens. gspo: by sequences)
            if conf.loss == "gspo":
                loss = loss * (mb.n_seqs / minibatch_seqs)
            else:
                loss = loss * (mb.n_tokens / minibatch_tokens[mb.minibatch])
            loss.backward()

            # Append metrics
            before = prox if conf.decoupled else pi_logp.detach()
            log_w.append((before - behav)[mask].float())
            clipped.append(clip[mask])
            entropies.append(entropy[mask])
            losses.append(loss.item())

            # Free memory
            del pi_logp, entropy, loss
            if device.type == "mps":
                # MPS caches per-pack-size blocks (~23 GiB); sync first so queued kernels finish (see docs/DESIGN.md).
                torch.mps.synchronize()
                torch.mps.empty_cache()

            # End of minibatch
            last = i + 1 == len(microbatches)
            if last or microbatches[i + 1].minibatch != mb.minibatch:
                grad_norms.append(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), conf.max_grad_norm
                    ).item()
                )
                self.optimizer.step()

                # Keep last step's gradients for unit tests
                if not last:
                    self.optimizer.zero_grad(set_to_none=True)

        return outputs | {
            "loss": sum(losses) / conf.n_minibatches,
            "grad_norm": sum(grad_norms) / len(grad_norms),
            "log_w": torch.cat(log_w),
            "clipped": torch.cat(clipped),
            "entropies": torch.cat(entropies),
        }

    # The sampler is doing evaluate with the current version, we wait
    def wait_eval(self, eval_queue: ProcessQueue, stop_event: Event) -> None:

        # Stop waiting if the sampler failed.
        while not stop_event.is_set():
            try:
                step, accuracy, format_rate, eval_s, answers = eval_queue.get(
                    timeout=1.0
                )

            except Empty:
                continue
            t = time.perf_counter() - self.begin
            self.logger.log(
                EvalMetrics(step, t, accuracy, format_rate, eval_s, answers)
            )
            print(
                f"EVAL step {step}: accuracy {accuracy:.3f}, format {format_rate:.2f}"
            )
            return

    def close(self) -> None:
        self.logger.close()
