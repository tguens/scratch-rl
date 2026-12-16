"""
Goal
-----
Build a simple system with:
1) a sampler - producing data
2) a trainer - consuming data produced by the sampler

Data/task
---------
See `tutorials_utils.ToyDataset`
Sequences [T, X0 | X1, ..., X_T, EOS]
- T ~ Pareto(lambda)
    Simulates a long-tailed length distribution
- X0 ~ Uniform(V), X_k = (X0 + k * SHIFT) modulo V
    Predictable distribution that should be learnable
A good model needs to understand the rule AND stop at the right time.

Notes
-----
The sampler reads full sequences from the dataset (no model), the trainer does next-token prediction.
- sync: one process; sample a batch, then train on it, in turn.
- async: two processes and a shared queue. The sampler process fills the queue all the time,
    the trainer (main process) consumes it.

The checkpoint is the starting point of the post-training in 2_rl_loop.py, where the sampler
is the model itself.

Command
-------
Run from the repo root:
    `python -m tutorials.1_sampler_trainer [--sync]`
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from queue import Empty, Queue

import torch
import torch.multiprocessing as tmp  # Wrapper around multiprocessing

from .tutorials_utils import (
    DEVICE,
    DataConf,
    ToyDataset,
    TransformerModel,
    create_model,
    evaluate,
    get_version,
    pad_consumer_side,
)


@dataclass
class PretrainConf:
    n_steps: int = 3000
    batch_size: int = 32
    lr: float = 1e-3
    eval_every: int = 1000
    log_every: int = 250
    queue_maxsize: int = 64  # async: the sampler is faster than the trainer
    ckpt_path: str = "checkpoints/tutorial_pretrain.pt"
    seed: int = 0


class Sampler:
    def __init__(self, dataset: ToyDataset, policy_version: Synchronized) -> None:
        self.dataset = dataset
        self.policy_version = policy_version

    def _generate_batch(self, batch_size: int, queue: ProcessQueue | Queue) -> None:
        # Tag the samples with the policy version at generation time.
        # NOTE: here the data does not depend on the weights; the tag only shows how far
        # ahead the sampler runs. It matters in 2_rl_loop.py (staleness).
        version = get_version(self.policy_version)
        queue.put((version, self.dataset.sequences(batch_size)))

    def step(
        self,
        batch_size: int,
        queue: ProcessQueue | Queue,
        stop: Event | None,
        seed: int = 0,
    ) -> None:
        # sync: one batch
        if stop is None:
            self._generate_batch(batch_size, queue)
            return

        # async: a process of its own, until stop
        torch.manual_seed(seed)  # process seed (avoid drawing the trainer's data)

        # --- Claude's notes ---
        # put() does not write to the pipe directly. It adds the item to a local
        # buffer, and a background "feeder" thread writes it into the shared pipe
        # (pickled bytes). The pipe has a fixed OS size: when full, the feeder
        # waits for the trainer to read.

        # At exit, a process waits for its feeder to flush its local buffer.
        # After the last train step, the trainer stops reading, but the samplers
        # still put samples: the pipe fills up, the feeder never finishes, the
        # sampler never exits, and w.join() hangs.
        # cancel_join_thread(): at exit, do not wait for the feeder; drop the
        # unsent samples (nobody would train on them).
        queue.cancel_join_thread()  # type: ignore
        while not stop.is_set():
            # NOTE: CPU tensors only: MPS tensors can't be sent with mp
            self._generate_batch(batch_size, queue)


class Trainer:
    def __init__(
        self,
        model: TransformerModel,
        conf: PretrainConf,
        data_cfg: DataConf,
        policy_version: Synchronized,
    ) -> None:
        self.model = model
        self.conf = conf
        self.data_cfg = data_cfg
        self.device = next(model.parameters()).device
        self.policy_version = policy_version

        self.optim = torch.optim.Adam(self.model.parameters(), lr=conf.lr)
        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=data_cfg.PAD_TOKEN)
        self.losses = []
        self.staleness = []
        self.n_steps = 0

    def step(self, queue: ProcessQueue | Queue, batch_size: int) -> None:
        t_start = time.perf_counter()
        n_ready = 0
        buffer = []
        versions = []  # Each element of the buffer has a "policy version"
        wait_time = 0.0

        while n_ready < batch_size:
            # if empty -> blocks the current thread and waits until an item is added
            t_wait = time.perf_counter()
            version, tensors = queue.get(block=True)
            wait_time += time.perf_counter() - t_wait

            versions += [version] * tensors.shape[0]
            n_ready += tensors.shape[0]
            buffer.append(tensors.to(self.device))

        # Pad and train
        tokens = pad_consumer_side(buffer, self.data_cfg.PAD_TOKEN)
        loss = self._train_step(tokens)

        # Measure staleness
        curr_version = get_version(self.policy_version)
        staleness = [curr_version - v for v in versions]
        self.staleness += staleness

        # Update policy version
        with self.policy_version.get_lock():
            self.policy_version.value += 1

        # Logging
        if self.n_steps % self.conf.log_every == 0:
            print(
                f"Ran {self.n_steps} on {tuple(tokens.shape)} - loss {loss:.4f}"
                f" - staleness mean {sum(staleness) / len(staleness):.2f} max {max(staleness)}"
                f" - wait {wait_time * 1e3:.1f} ms / step {(time.perf_counter() - t_start) * 1e3:.1f} ms"
            )
        self.n_steps += 1

    def _train_step(self, tokens: torch.Tensor) -> float:
        self.optim.zero_grad()

        # Get logits
        logits = self.model(tokens[:, :-1])

        # Prompt tokens ignored in the loss
        targets = tokens[:, 1:].clone()
        targets[:, : self.data_cfg.PROMPT_LEN - 1] = self.data_cfg.PAD_TOKEN
        loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        self.optim.step()

        # NOTE: store a scalar so the training graph is not retained.
        detached_loss = loss.item()
        self.losses.append(detached_loss)
        return detached_loss


def run_sync(conf: PretrainConf, data_cfg: DataConf, device: str) -> TransformerModel:
    torch.manual_seed(conf.seed)
    policy_version = tmp.Value("i", 0)  # version shared by both sides
    dataset = ToyDataset(data_cfg)
    sampler = Sampler(dataset, policy_version)
    model = create_model(device, data_cfg)
    trainer = Trainer(model, conf, data_cfg, policy_version)

    # NOTE: in the sync case, it would be faster to allocate the tensor
    # ahead of time instead of constructing a queue
    queue = Queue()
    for step in range(conf.n_steps):
        sampler.step(conf.batch_size, queue, None)
        trainer.step(queue, conf.batch_size)
        if (step + 1) % conf.eval_every == 0:
            print_eval(model, dataset)
    return model


def run_async(conf: PretrainConf, data_cfg: DataConf, device: str) -> TransformerModel:
    """Pretty standard formulation
    sampler (process) --> queue (samples) --> trainer (main process): get B samples -> train -> version += 1
    """
    torch.manual_seed(conf.seed)
    policy_version = tmp.Value("i", 0)
    dataset = ToyDataset(data_cfg)
    sampler = Sampler(dataset, policy_version)
    model = create_model(device, data_cfg)
    trainer = Trainer(model, conf, data_cfg, policy_version)

    # Bounded: without a model, the sampler is faster than the trainer.
    # put() blocks when the queue is full.
    queue = tmp.Queue(maxsize=conf.queue_maxsize)
    stop = tmp.Event()

    # NOTE: the trainer runs in the main process. As a Process target, its MPS model
    # must be pickled, and MPS tensors cannot be pickled. -> don't make it a "process"
    worker = tmp.Process(
        target=sampler.step, args=(conf.batch_size, queue, stop, conf.seed + 1)
    )
    worker.start()

    for step in range(conf.n_steps):
        trainer.step(queue, conf.batch_size)
        if (step + 1) % conf.eval_every == 0:
            print_eval(model, dataset)

    # Set the stop
    stop.set()
    # Drain: a sampler blocked on put() into the full queue can then see `stop`
    while worker.is_alive():
        try:
            queue.get(timeout=0.1)
        except Empty:
            pass
    worker.join()
    return model


def print_eval(model: TransformerModel, dataset: ToyDataset) -> None:
    result = evaluate(model, dataset, n_samples=512)
    print(
        "  eval (exact match): " + " ".join(f"{k} {v:.3f}" for k, v in result.items())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--device", default=DEVICE)  # MPS when available, else CPU
    args = parser.parse_args()

    tmp.set_start_method(
        "spawn", force=True
    )  # Linux defaults to fork; spawn needs queues/values from the spawn context

    conf = PretrainConf()
    begin = time.perf_counter()
    run = run_sync if args.sync else run_async
    model = run(conf, DataConf(), args.device)

    os.makedirs(os.path.dirname(conf.ckpt_path), exist_ok=True)
    torch.save(model.state_dict(), conf.ckpt_path)
    print(f"Saved {conf.ckpt_path} - DONE {time.perf_counter() - begin:.1f} s")
