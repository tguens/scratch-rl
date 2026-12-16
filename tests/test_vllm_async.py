"""Async invariants, fuzzed over seeds and max_ahead: the real VLLMSampler
and Trainer._collect_batch, with a fake vLLM server (long-tailed random delays). CPU, no model.

- staleness <= max_ahead for every group used
- each group is used once
- policy versions only increase; the version tag is <= the weights the request
  started on (so in keep mode, the logged staleness is an upper bound)
- no deadlock
- filter on: groups used have unequal rewards (unless the cap is hit)
"""

import os
import random
import sys
import tempfile
import threading
import time
import unittest
from multiprocessing import Value
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sampler as sampler_mod
from utils.dataset import GSM8KDataset
from main import AsyncConf
from trainer import MetricsLogger, Trainer, TrainerConf

BATCH_GROUPS, GROUP_SIZE, N_STEPS, TIMEOUT = 4, 2, 25, 60


class FakeServer:
    """Sleeps a Pareto time. The completion carries the request seed (a unique group
    id) in token_ids, and the version when the request started in logprobs."""

    def __init__(self, rng, policy_version):
        self.rng, self.policy_version, self.base_url = rng, policy_version, "http://fake"

    def start(self):
        pass

    def abort(self):
        pass

    def generate_completions(self, prompts, sampling_params):
        v_start = self.policy_version.value
        time.sleep(min(0.2, 0.002 * self.rng.paretovariate(1.5)))
        return [
            SimpleNamespace(prompt_token_ids=[1], token_ids=[sampling_params["seed"]],
                            logprobs=[float(v_start)], text="")
            for _ in range(sampling_params["n"])
        ]


def run(seed, max_ahead, filter_groups=False):
    rng = random.Random(seed)
    policy_version, n_submitted = Value("i", 0), Value("i", 0)
    queue, stop = Queue(), threading.Event()
    r = {"steps": 0, "staleness": [], "ids": [], "versions": [], "tag_ok": True, "error": None,
         "n_filtered": 0, "filter_ok": True}

    # The trainer's batch loop, without a real model
    conf = TrainerConf(group_size=GROUP_SIZE, batch_groups=BATCH_GROUPS, max_ahead=max_ahead,
                       max_tokens=8, filter_groups=filter_groups)
    logger = MetricsLogger(os.path.join(tempfile.mkdtemp(), "metrics.jsonl"), {})
    trainer_obj = Trainer(conf, torch.nn.Linear(1, 1), None, logger,  # type: ignore[arg-type]
                          policy_version, n_submitted)

    def trainer():
        try:
            for step in range(N_STEPS):
                batch, _, n_filtered = trainer_obj._collect_batch(step, queue, stop)
                r["n_filtered"] += n_filtered
                if stop.is_set():
                    return
                for version, group in batch:
                    r["staleness"].append(step - version)
                    r["ids"].append(group[0].token_ids[0])
                    r["tag_ok"] &= group[0].logprobs[0] >= version
                    if filter_groups and n_filtered < 4 * BATCH_GROUPS:
                        r["filter_ok"] &= len({s.reward for s in group}) > 1
                time.sleep(0.005 * rng.random())  # train step
                with policy_version.get_lock():  # weight sync
                    policy_version.value += 1
                r["versions"].append(policy_version.value)
                r["steps"] += 1
        except Exception as e:  # noqa: BLE001
            r["error"] = e
        finally:
            stop.set()

    prompts = {"fake": dict(chat=False, stop=None,
                            reward_fn=lambda text, answer, fast=False: {"reward": float(rng.random() < 0.5)})}
    with patch.object(sampler_mod, "VLLMServer", lambda **_: FakeServer(rng, policy_version)), \
         patch.object(sampler_mod, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _: None)), \
         patch.object(sampler_mod, "PROMPTS", prompts), \
         patch.object(sampler_mod.Sampler, "grade",  # the fake reward is a lambda: no child process
                      lambda self, text, answer, fast, timeout=10: self.reward_fn(text, answer, fast=fast)):
        conf = AsyncConf(
            model_id="fake", group_size=GROUP_SIZE, batch_groups=BATCH_GROUPS, max_ahead=max_ahead,
            max_tokens=8, n_threads=8, seed=1000 * seed, prompt="fake", eval_size=0,
        )
        sampler = sampler_mod.VLLMSampler(
            conf, GSM8KDataset("train", "r1_zero.prompt"),
            GSM8KDataset("test", "r1_zero.prompt"), host="h", port=0,
        )
        t = threading.Thread(target=trainer)
        watchdog = threading.Timer(TIMEOUT, stop.set)
        t.start()
        watchdog.start()
        # The sampler grades in its own thread with SIGALRM: run it in the main thread
        sampler(queue, Queue(), stop, policy_version, n_submitted)
        t.join(5)
        watchdog.cancel()
    logger.close()
    return r


def _ok_reward(text, answer, fast=True):
    return {"reward": 1.0, "format_reward": 1.0, "answer_reward": 1.0}


def _stuck_reward(text, answer, fast=True):  # a C-level call SIGALRM cannot stop
    while True:
        pass


class TestGrade(unittest.TestCase):
    def test_timeout(self):
        conf = AsyncConf(eval_size=0)
        sampler = sampler_mod.Sampler(None, None, conf, GSM8KDataset("train"), GSM8KDataset("test"))
        sampler.reward_fn = _ok_reward
        # timeout=1: the child needs longer to start, and that time must not count
        self.assertEqual(sampler.grade("x", "1", fast=True, timeout=1)["reward"], 1.0)
        sampler.reward_fn = _stuck_reward
        t0 = time.time()
        self.assertEqual(sampler.grade("x", "1", fast=True, timeout=2)["reward"], 0.0)
        self.assertLess(time.time() - t0, 10)
        sampler.reward_fn = _ok_reward
        self.assertEqual(sampler.grade("x", "1", fast=True, timeout=1)["reward"], 1.0)  # new pool


class TestAsyncInvariants(unittest.TestCase):
    def test_fuzz(self):
        for filter_groups in (False, True):
            for max_ahead in (0, 1, 2):
                for seed in range(8):
                    with self.subTest(max_ahead=max_ahead, seed=seed, filter_groups=filter_groups):
                        r = run(seed, max_ahead, filter_groups)
                        self.assertIsNone(r["error"])
                        self.assertEqual(r["steps"], N_STEPS, "deadlock or early stop")
                        self.assertLessEqual(max(r["staleness"]), max_ahead)
                        self.assertEqual(len(r["ids"]), len(set(r["ids"])), "group used twice")
                        self.assertEqual(r["versions"], list(range(1, N_STEPS + 1)))
                        self.assertTrue(r["tag_ok"], "version tag above the weights used")
                        self.assertTrue(r["filter_ok"], "group with equal rewards used")
                        self.assertEqual(r["n_filtered"] > 0, filter_groups)

if __name__ == "__main__":
    unittest.main()
