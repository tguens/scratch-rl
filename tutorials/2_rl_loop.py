"""
Goal
-----
Build a true (simplified) trainer-sampler loop. 
The sampler is now the model itself (G responses per prompt) the trainer rewards them and runs one policy-gradient step.

Data/task
---------
Same as `1_sampler_trainer.py` - see `tutorials_utils.ToyDataset`

Notes
-----
- The workflow with two processes (torch.distributed, gloo):
    rank 0 - trainer: queue.get -> reward -> RLOO advantage -> loss -> step -> version += 1 -> broadcast
    rank 1 - sampler: prompts -> generate (KV cache) -> queue.put
    Control plane: queue / stop / policy_version. Data plane: torch.distributed (broadcast_weights).

- In-flight weight updates: the sampler joins the trainer's broadcast between two decode steps.
    The KV cache keeps the entries computed with the old weights.
    -> one response can mix tokens from several policy versions.

- max_ahead: the sampler starts a batch only if it will be trained at most max_ahead steps
    after its first weights (staleness bound).

The samples are off-policy (pi_behav != pi_theta), two losses:
- pg: plain policy gradient, no off-policy correction (biased).
- tis: truncated importance sampling, weight min(pi_theta / pi_behav, c) (IMPALA, PipelineRL).
Decoupled PPO (AReaL), clipping, minibatches, etc: see src.

Command
-------
Run from the repo root (needs the checkpoint of 1_sampler_trainer.py):
    `python -m tutorials.2_rl_loop [--loss pg]`
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import InitVar, dataclass, field
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from typing import Literal

import torch
import torch.distributed as dist
import torch.multiprocessing as tmp

from .tutorials_utils import (
    DEVICE,
    DataConf,
    ToyDataset,
    TransformerModel,
    broadcast_weights,
    compute_reward,
    create_model,
    evaluate,
    get_log_probs,
    get_version,
    init_dist,
    rloo_advantage,
    sample,
)

TRAINER_RANK = 0
WORLD_SIZE = 2  # one trainer, one sampler


@dataclass
class PosttrainConf:
    loss: Literal["pg", "tis"] = "tis"
    init_ckpt: str = "checkpoints/tutorial_pretrain.pt"  # 1_sampler_trainer.py
    n_steps: int = 200
    n_prompts: int = 8  # prompts per train step (and per sampler batch)
    group_size: int = 8  # G responses per prompt
    window: int = 1  # reward: EOS + the `window` tokens before it
    max_ahead: int = 4  # max steps between the sampler's weights and the train step
    c_clip: float = 5.0  # IS truncation (tis)
    lr: float = 1e-4
    eval_every: int = 50
    log_every: int = 10
    seed: int = 0


@dataclass
class PosttrainMetrics:
    """NOTE: InitVar -> mark field as init-only, passed to the __init__/ __post_init__
    but not stored as an instance attribute. We keep scalars only."""

    rewards: InitVar[torch.Tensor]  # (B,)
    resp_lens: InitVar[torch.Tensor]  # (B,) response tokens, EOS included
    log_w: InitVar[torch.Tensor]  # log(pi / mu) per response token, before the update
    loss: float
    staleness: int  # trainer version - first weights version of the batch
    inflight_updates: int  # weight updates during the generation of the batch
    step_time: float  # s, wait included
    wait_time: float  # s, trainer blocked on the queue -> idle
    reward: float = field(init=False)
    resp_len: float = field(init=False)
    ess: float = field(init=False)

    def __post_init__(
        self, rewards: torch.Tensor, resp_lens: torch.Tensor, log_w: torch.Tensor
    ) -> None:
        w = log_w.exp()
        self.reward = rewards.mean().item()
        self.resp_len = resp_lens.float().mean().item()
        # Ess: (sum w)^2 / (N sum w^2): 1 = on-policy
        self.ess = (w.sum() ** 2 / (w.numel() * (w**2).sum())).item()

    def __str__(self) -> str:
        return (
            f"loss {self.loss:+.4f} reward {self.reward:.3f} resp_len {self.resp_len:.1f}"
            f" ess {self.ess:.3f} staleness {self.staleness} inflight {self.inflight_updates}"
            f" wait {self.wait_time * 1e3:.0f}/{self.step_time * 1e3:.0f} ms"
        )


# ---- Losses ----
# pi_logp, mu_logp: (B, T) log-probs of the sampled tokens (pi_logp has gradients)
# advantages: (B, 1); mask: (B, T) - 0/1 on the response tokens

# No off-policy correction: plain policy gradient (baseline)
def pg_loss(
    pi_logp: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return -(pi_logp * advantages * mask).sum() / mask.sum()


def tis_loss(
    pi_logp: torch.Tensor,
    mu_logp: torch.Tensor,
    advantages: torch.Tensor,
    c: float,
    mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        log_rs = (pi_logp - mu_logp).clamp(max=math.log(c))  # truncated IS weight

    pre_mask_loss = pi_logp * torch.exp(log_rs) * advantages
    return -(pre_mask_loss * mask).sum() / mask.sum()


# -------------------------- #
#          Sampler           #
# -------------------------- #
class Sampler:
    def __init__(
        self,
        model: TransformerModel,
        dataset: ToyDataset,
        policy_version: Synchronized,
        temperature: float = 1.0,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.policy_version = policy_version  # the trainer's version
        self.weights_version = 0  # the version of self.model
        self.temperature = temperature

    def _sync_weights(self) -> None:
        # Join a pending broadcast: the trainer blocks in it until the sampler joins
        if get_version(self.policy_version) != self.weights_version:
            self.weights_version = broadcast_weights(
                self.model,
                model_version=-1,
                src=TRAINER_RANK,
                bucket_numel=self.dataset.cfg.BUCKET_NUMEL,
                group=None,
            )

    @torch.no_grad()
    def __call__(
        self, prompts: torch.Tensor
    ) -> tuple[int, int, torch.Tensor, torch.Tensor]:
        """Same as tutorials_utils.generate (static batch), with in-flight weight updates.
        Returns the first and last weights versions, tokens (B, L), log-probs (B, L).
        """
        cfg = self.dataset.cfg
        B, P = prompts.shape
        first_version = self.weights_version

        tokens = torch.full((B, cfg.MAX_LEN), cfg.PAD_TOKEN, dtype=torch.long)
        tokens[:, :P] = prompts
        # 0 (not -inf) on prompt and PAD: avoids exp(x - (-inf)) * 0 mask = NaN later on
        log_probs = torch.zeros(B, cfg.MAX_LEN)
        temperatures = torch.full((B,), self.temperature)

        # Row i -> slot slots[i]
        kv_cache = self.model.new_kv_cache(B, cfg.MAX_LEN)
        slots = kv_cache.alloc(B)

        rows = torch.arange(B)  # unfinished rows
        x = tokens[:, :P]  # prefill
        for j in range(P, cfg.MAX_LEN):
            # In-flight weight update, between two decode steps (KV cache kept)
            self._sync_weights()

            logits = self.model(x, kv_cache, slots[rows])[:, -1]
            next_toks, next_log_probs = sample(
                logits, temperatures[rows], cfg.PAD_TOKEN
            )
            tokens[rows, j] = next_toks
            log_probs[rows, j] = next_log_probs

            # Finished rows leave the batch (their slots stay unused)
            rows = rows[next_toks.ne(cfg.EOS_TOKEN)]
            if len(rows) == 0:
                break
            x = tokens[rows, j : j + 1]  # decode: the last token only

        # Sequences that reach MAX_LEN without EOS are sent truncated
        return (
            first_version,
            self.weights_version,
            tokens[:, : j + 1],
            log_probs[:, : j + 1],
        )

    def run(self, queue: ProcessQueue, stop: Event, conf: PosttrainConf) -> None:
        # --- Claude's notes ---
        # put() does not write to the pipe directly. It adds the item to a local
        # buffer, and a background "feeder" thread writes it into the shared pipe.
        # At exit, a process waits for its feeder to flush its local buffer: if nobody
        # reads anymore, it hangs. cancel_join_thread(): at exit, drop the unsent samples.
        queue.cancel_join_thread()  # type: ignore

        n_started = 0  # batches started; batch i is trained at step i (version i)
        while not stop.is_set():
            self._sync_weights()

            # Gate: start a batch only if it will be trained with staleness <= max_ahead
            # Not admitted: wait for the trainer (next step -> broadcast -> weights_version + 1)
            if n_started - self.weights_version > conf.max_ahead:
                time.sleep(0.001)
                continue

            # The G responses of a prompt are consecutive rows (RLOO groups)
            prompts = self.dataset.prompts(conf.n_prompts)
            queue.put(self(prompts.repeat_interleave(conf.group_size, dim=0)))
            n_started += 1


# -------------------------- #
#          Trainer           #
# -------------------------- #
class Trainer:
    def __init__(
        self,
        model: TransformerModel,
        conf: PosttrainConf,
        dataset: ToyDataset,
        policy_version: Synchronized,
    ) -> None:
        self.model = model
        self.conf = conf
        self.dataset = dataset
        self.device = next(model.parameters()).device
        self.policy_version = policy_version

        self.optim = torch.optim.Adam(self.model.parameters(), lr=conf.lr)
        self.metrics = []  # one PosttrainMetrics per step

    def step(self, queue: ProcessQueue) -> PosttrainMetrics:
        t_start = time.perf_counter()

        # Policy version -> only the trainer changes it
        curr_version = get_version(self.policy_version)

        # One queue item = one sampler batch = one train step
        # if queue empty -> blocks the current thread and waits until an item is added
        first_version, last_version, tokens, behav_logprobs = queue.get(block=True)
        wait_time = time.perf_counter() - t_start

        stats = self._train_step(tokens.to(self.device), behav_logprobs.to(self.device))

        # Update policy version
        with self.policy_version.get_lock():
            self.policy_version.value += 1

        # ----------------------- #
        # Comm trainer <> sampler #
        # ----------------------- #
        broadcast_weights(
            self.model,
            model_version=get_version(self.policy_version),
            src=TRAINER_RANK,
            bucket_numel=self.dataset.cfg.BUCKET_NUMEL,
            group=None,
        )

        metrics = PosttrainMetrics(
            **stats,  # type: ignore
            staleness=curr_version - first_version,
            inflight_updates=last_version - first_version,
            step_time=time.perf_counter() - t_start,
            wait_time=wait_time,
        )
        self.metrics.append(metrics)
        return metrics

    def _train_step(
        self, tokens: torch.Tensor, behav_logprobs: torch.Tensor
    ) -> dict[str, float | torch.Tensor]:
        # Unroll
        cfg = self.dataset.cfg
        PAD_TOKEN, PROMPT_LEN = cfg.PAD_TOKEN, cfg.PROMPT_LEN
        conf = self.conf

        # Compute advantage
        answers = self.dataset.ground_truth(tokens)
        rewards = compute_reward(tokens, answers, conf.window)
        advantages = rloo_advantage(rewards, conf.group_size)  # (B, 1)

        # Logits at column j predict token j + 1: align everything with the targets
        targets = tokens[:, 1:]
        behav_logprobs = behav_logprobs[:, 1:]
        cols = torch.arange(1, tokens.shape[1], device=tokens.device)
        mask = ((cols >= PROMPT_LEN) & targets.ne(PAD_TOKEN)).float()  # Mask Prompt+PAD

        pi = get_log_probs(self.model(tokens[:, :-1]), targets, PAD_TOKEN)
        if conf.loss == "pg":  # no off-policy correction (baseline)
            loss = pg_loss(pi, advantages, mask)
        else:  # truncated IS
            loss = tis_loss(pi, behav_logprobs, advantages, conf.c_clip, mask)

        # Backprop
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        # Raw outputs -> PosttrainMetrics
        return {
            "loss": loss.item(),
            "rewards": rewards,
            "resp_lens": mask.sum(1),
            "log_w": (pi.detach() - behav_logprobs)[mask.bool()],
        }


def print_eval(step: int, model: TransformerModel, dataset: ToyDataset) -> None:
    result = evaluate(model, dataset, n_samples=256)
    print(
        f"  eval {step} (exact match): "
        + " ".join(f"{k} {v:.3f}" for k, v in result.items())
    )


def run_posttrain(
    rank: int,
    conf: PosttrainConf,
    data_cfg: DataConf,
    queue: ProcessQueue,
    stop: Event,
    policy_version: Synchronized,
    device: str,
) -> None:
    """One process per rank. Rank 0: trainer. Rank 1: sampler."""
    torch.manual_seed(conf.seed + rank)  # seed process (avoid drawing same prompts)
    init_dist(rank, WORLD_SIZE)
    is_trainer = rank == TRAINER_RANK
    dataset = ToyDataset(data_cfg)

    # Each rank builds its own model; rank 0 holds the reference weights
    if is_trainer:
        model = create_model(device, data_cfg)  # MPS; copied to CPU to send
        model.load_state_dict(torch.load(conf.init_ckpt, map_location=device))
    else:
        model = create_model("cpu", data_cfg)  # gloo: CPU tensors

    # Initial weights: rank 0 -> sampler (a collective: every rank calls it)
    broadcast_weights(
        model, 0, src=TRAINER_RANK, bucket_numel=data_cfg.BUCKET_NUMEL, group=None
    )

    if is_trainer:
        trainer = Trainer(model, conf, dataset, policy_version)
        print_eval(0, model, dataset)
        for step in range(conf.n_steps):
            metrics = trainer.step(queue)
            if step % conf.log_every == 0:
                print(f"Ran {step} - {metrics}")
            if (step + 1) % conf.eval_every == 0:
                print_eval(step + 1, model, dataset)
        stop.set()

    else:
        sampler = Sampler(model, dataset, policy_version)
        sampler.run(queue, stop, conf)

    dist.barrier()  # no rank tears down while another is still in a collective
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", default="tis")  # tis, pg
    parser.add_argument("--device", default=DEVICE)  # MPS when available, else CPU
    args = parser.parse_args()
    # Linux defaults to fork; tmp.spawn needs queues/values from the spawn context
    tmp.set_start_method("spawn", force=True)

    conf = PosttrainConf(loss=args.loss)
    assert os.path.exists(conf.init_ckpt), "run 1_sampler_trainer.py first"
    queue, stop, policy_version = tmp.Queue(), tmp.Event(), tmp.Value("i", 0)
    tmp.spawn(  # type: ignore
        run_posttrain,
        args=(conf, DataConf(), queue, stop, policy_version, args.device),
        nprocs=WORLD_SIZE,
    )
