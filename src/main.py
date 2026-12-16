"""Two processes: rank 0 = Trainer (trainer.py), rank 1 = Sampler (sampler.py); queues/counters + weight sync."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event

import torch
import torch.distributed as dist
import torch.multiprocessing as tmp
from sampler import PROMPTS, MiniTorchSampler, SamplerConf, VLLMSampler
from trainer import MetricsLogger, Trainer, TrainerConf, get_model_and_tokenizer
from utils.dataset import GSM8KDataset
from utils.torch_server import TorchWeightSync, init_dist
from utils.vllm_utils import VLLMWeightSync

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
TRAINER_RANK = 0


@dataclass
class AsyncConf(SamplerConf, TrainerConf):
    """Run-level configuration combining SamplerConf, TrainerConf, backend, and I/O."""

    dataset: str = "gsm8k"  # data/<dataset>/{train,test}.jsonl ("gsm8k" or "math")
    backend: str = "vllm"  # "vllm" or "torch" (MiniTorchServer, Qwen2 only)
    server_slots: int = 16  # torch backend: KV-cache slots (max sequences in flight)
    server_device: str | None = None  # torch backend device (None -> cuda:1 / mps / cpu)
    host: str = "127.0.0.1"  # vLLM server host
    port: int = 8000  # vLLM server port
    # Weight-sync mode: "keep" (PipelineRL: keep KV cache), "abort" (AReaL: recompute KV on
    # torch; unfinished on vLLM), or "wait" (drain in-flight requests first).
    sync_mode: str = "keep"
    master_port: int = 29500  # torch backend: torch.distributed port
    # Legacy padded-batch cap; if set, overrides microbatch_tokens = microbatch_size * max_model_len.
    microbatch_size: int | None = None
    out_path: str = os.path.join(BASE_PATH, ".cache", "metrics_vllm.jsonl")
    wandb_project: str | None = None  # None: log to out_path only
    # vLLM server settings (read by scripts/launch.sh).
    vllm_util: float = 0.3
    max_model_len: int = 2048  # prompt + response
    max_num_seqs: int = 256

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def server_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.autocast else torch.float32

    def __post_init__(self) -> None:
        super().__post_init__()  # TrainerConf: autocast
        assert self.sync_mode in ("keep", "abort", "wait"), self.sync_mode
        if self.microbatch_size is not None:
            self.microbatch_tokens = self.microbatch_size * self.max_model_len


def main(
    rank: int,
    conf: AsyncConf,
    async_queue: ProcessQueue,  # groups: sampler -> trainer
    eval_queue: ProcessQueue,  # eval results: sampler -> trainer
    stop_event: Event,
    policy_version: Synchronized,
    n_submitted: Synchronized,  # shared count of submitted groups (staleness gate)
) -> None:
    """Rank 0 runs n_steps (waiting for evals at 0, eval_every, ..., n_steps); rank 1 generates rollouts and evals."""
    torch.manual_seed(conf.seed + rank)
    is_trainer = rank == TRAINER_RANK

    # torch backend uses a 2-rank process group for weight sync (Gloo on Mac/CPU, NCCL on CUDA).
    # vLLM uses its own NCCL group between the trainer and the vLLM server.
    if conf.backend == "torch":
        os.environ["MASTER_PORT"] = str(conf.master_port)
        init_dist(rank, world_size=2)

    if is_trainer:
        # Explicit device index ("cuda:0") is required by torch.cuda.set_device for NCCL init.
        device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        model, _ = get_model_and_tokenizer(conf.model_id, device=device)

        if conf.backend == "vllm":
            weight_sync = VLLMWeightSync(conf.base_url, model, conf.sync_mode)
        else:
            weight_sync = TorchWeightSync(
                model, src=TRAINER_RANK, dtype=conf.server_dtype
            )
        logger = MetricsLogger(conf.out_path, asdict(conf), conf.wandb_project)
        trainer = Trainer(conf, model, weight_sync, logger, policy_version, n_submitted)

        for step in range(conf.n_steps):
            if conf.eval_size and step % conf.eval_every == 0:
                trainer.wait_eval(eval_queue, stop_event)
            if not trainer.step(step, async_queue, stop_event):
                break

        if conf.eval_size:
            trainer.wait_eval(eval_queue, stop_event)
        trainer.close()
        stop_event.set()

    else:
        print("Sampler start")
        prompt_file = f"{PROMPTS[conf.prompt].get('file', conf.prompt)}.prompt"
        prompt_dataset = GSM8KDataset("train", prompt_file, dataset=conf.dataset)
        eval_dataset = GSM8KDataset("test", prompt_file, dataset=conf.dataset)

        if conf.backend == "vllm":
            sampler = VLLMSampler(
                conf,
                prompt_dataset,
                eval_dataset,
                host=conf.host,
                port=conf.port,
            )
        else:
            sampler = MiniTorchSampler(
                conf,
                prompt_dataset,
                eval_dataset,
                device=conf.server_device
                or (
                    "cuda:1"
                    if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu"
                ),
                dtype=conf.server_dtype,
                slots=conf.server_slots,
                L_max=conf.max_model_len,
                recompute_kv_on_update=conf.sync_mode == "abort",
                wait_on_update=conf.sync_mode == "wait",
            )
            sampler.server.init_weight_sync(policy_version, src=TRAINER_RANK)

        sampler(async_queue, eval_queue, stop_event, policy_version, n_submitted)
        sampler.server.stop()

        # Exit even if the trainer did not drain every item from the queues.
        async_queue.cancel_join_thread()
        eval_queue.cancel_join_thread()

    if conf.backend == "torch":
        dist.barrier()  # wait so neither rank tears down mid-collective
        dist.destroy_process_group()


def run(conf: AsyncConf) -> None:
    """Spawn the 2-process trainer + sampler loop for `conf`."""
    tmp.set_start_method("spawn", force=True)
    async_queue, eval_queue, stop_event = tmp.Queue(), tmp.Queue(), tmp.Event()
    policy_version, n_submitted = tmp.Value("i", 0), tmp.Value("i", 0)
    args = (conf, async_queue, eval_queue, stop_event, policy_version, n_submitted)
    tmp.spawn(main, args=args, nprocs=2)  # type: ignore


if __name__ == "__main__":
    run(AsyncConf())
