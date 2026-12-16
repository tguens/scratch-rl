"""Weight sync trainer -> MiniTorchServer (TorchWeightSync, utils/torch_server.py): 2 processes, gloo.
The trainer (HF model, as in main.py) sends 3 updates at random times while the server
generates; the server starts from random weights, so all its weights come from the broadcast.
"""

import os
import random
import socket
import sys
import time
import unittest
from pathlib import Path

import torch
import torch.multiprocessing as tmp

ROOT = Path(__file__).resolve().parents[1] / "src"
TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
N_UPDATES = 3


def checksum(model):
    # Sum of the weights: the server is fp32 and gets fp32 weights, so the two sides are equal
    return sum(p.detach().cpu().double().sum().item() for p in model.parameters())


def worker(rank, port, policy_version, results, server_device):
    sys.path.insert(0, str(ROOT))
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from utils.model import Qwen2ForCausalLM
    from utils.torch_server import MiniTorchServer, TorchWeightSync, init_dist

    import torch.distributed as dist

    os.environ["MASTER_PORT"] = str(port)
    init_dist(rank, 2)

    if rank == 0:  # trainer
        model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
        weight_sync = TorchWeightSync(model, src=0, dtype=torch.float32)  # check + first sync
        results.put(("trainer", 0, checksum(model)))

        for version in range(1, N_UPDATES + 1):
            time.sleep(random.uniform(0.0, 0.5))
            with torch.no_grad():  # a fake optimizer step
                for p in model.parameters():
                    p.add_(0.1 * torch.randn_like(p))
            weight_sync.sync(policy_version)
            results.put(("trainer", version, checksum(model)))

    else:  # server: random weights, generates while the trainer sends updates
        torch.manual_seed(123)
        model = Qwen2ForCausalLM(AutoConfig.from_pretrained(TINY)).to(server_device)
        tokenizer = AutoTokenizer.from_pretrained(TINY)
        server = MiniTorchServer(model, tokenizer, slots=4, L_max=64, recompute_kv_on_update=True)

        server.init_weight_sync(policy_version, src=0)
        results.put(("server", server.weights_version, checksum(model)))

        server.start()
        n_calls, deadline = 0, time.time() + 60  # a broken sync fails, not hangs
        while server.weights_version < N_UPDATES:
            assert time.time() < deadline, f"stuck at version {server.weights_version}"
            server.generate_completions(["hello world"], dict(n=2, max_tokens=8))
            n_calls += 1
        server.stop()
        results.put(("server", server.weights_version, checksum(model)))
        results.put(("calls", n_calls, 0.0))

    dist.barrier()
    dist.destroy_process_group()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestWeightSync(unittest.TestCase):
    def test_two_processes(self):
        for server_device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
            with self.subTest(server_device=server_device):
                self.check(server_device)

    def check(self, server_device):
        ctx = tmp.get_context("spawn")
        policy_version, results = ctx.Value("i", 0), ctx.Queue()
        args = (free_port(), policy_version, results, server_device)
        tmp.spawn(worker, args=args, nprocs=2)

        sums, n_calls = {}, 0
        while not results.empty():
            who, version, value = results.get()
            if who == "calls":
                n_calls = version
            else:
                sums[who, version] = value

        print(f"weight sync ({server_device}): {N_UPDATES} updates during {n_calls} generate calls")
        # First sync: the server's random weights are replaced by the trainer's
        self.assertEqual(sums["server", 0], sums["trainer", 0])
        # After the updates (sent during generation): the trainer's last weights
        self.assertEqual(sums["server", N_UPDATES], sums["trainer", N_UPDATES])
        self.assertNotAlmostEqual(sums["trainer", 0], sums["trainer", N_UPDATES], places=3)


if __name__ == "__main__":
    unittest.main()
