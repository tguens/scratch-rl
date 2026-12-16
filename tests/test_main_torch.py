"""main.py with backend="torch": the real 2 processes (Trainer, Sampler + MiniTorchServer),
gloo weight sync, tiny model, a few steps. Checks the wiring end to end, without vLLM.
(The weights themselves: tests/test_weight_sync.py.)
"""

import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

import torch.multiprocessing as tmp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import AsyncConf, main

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(**kw):
    """main with the torch backend, 3 steps; returns the train and eval records."""
    out_path = os.path.join(tempfile.mkdtemp(), "metrics.jsonl")
    conf = AsyncConf(
        model_id=TINY,
        backend="torch",
        n_steps=3,
        batch_groups=2,
        group_size=2,
        max_tokens=8,
        n_threads=4,
        microbatch_size=2,
        eval_size=2,
        eval_every=2,
        server_slots=8,
        max_model_len=512,
        out_path=out_path,
        master_port=free_port(),
        **kw,
    )
    ctx = tmp.get_context("spawn")
    async_queue, eval_queue, stop_event = ctx.Queue(), ctx.Queue(), ctx.Event()
    policy_version, n_submitted = ctx.Value("i", 0), ctx.Value("i", 0)
    args = (conf, async_queue, eval_queue, stop_event, policy_version, n_submitted)
    tmp.spawn(main, args=args, nprocs=2)

    with open(out_path) as f:
        records = [json.loads(line) for line in f]
    train = [r for r in records if r["type"] == "train"]
    evals = [r for r in records if r["type"] == "eval"]
    print(f"main torch {kw}: {len(train)} train steps, evals at {[r['step'] for r in evals]}")
    assert policy_version.value == conf.n_steps  # one weight sync per step
    return train, evals


class TestMainTorch(unittest.TestCase):
    def test_async(self):  # keep mode, max_ahead 1 (PipelineRL)
        train, evals = run(sync_mode="keep", max_ahead=1)
        self.assertEqual([r["step"] for r in train], [0, 1, 2])
        self.assertEqual([r["step"] for r in evals], [0, 2, 3])  # every 2 steps + final
        self.assertTrue(all(max(r["staleness"]) <= 1 for r in train))
        self.assertTrue(all(len(r["answers"]) == 2 for r in evals))  # eval texts logged

    def test_sync(self):  # wait mode, max_ahead 0: on-policy
        train, _ = run(sync_mode="wait", max_ahead=0)
        self.assertEqual([r["step"] for r in train], [0, 1, 2])
        self.assertTrue(all(r["staleness"] == [0, 0] for r in train))
        self.assertTrue(all(r["updates_spanned"] == [0, 0] for r in train))


if __name__ == "__main__":
    unittest.main()
