"""Unit tests for vllm_utils client/launcher helpers and drgrpo_grader reward wrappers."""

import http.server
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils import drgrpo_grader, vllm_utils


class _FakeVLLMHandler(http.server.BaseHTTPRequestHandler):
    requests_log: list[tuple[str, str, dict | None]] = []
    health_status: int = 200

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        self.requests_log.append(("GET", self.path, None))
        if self.path == "/health":
            self.send_response(self.health_status)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
        self.requests_log.append(("POST", self.path, body))
        if self.path in ("/abort_requests", "/reset_prefix_cache", "/resume") or self.path.startswith("/pause"):
            self.send_response(200)
            self.end_headers()
            return
        if self.path == "/v1/completions":
            prompts = body["prompt"]
            # Return choices in reverse index order to verify sorting by index.
            choices = [
                {
                    "index": i,
                    "text": f"out:{p}",
                    "token_ids": [10 + i, 20 + i],
                    "prompt_token_ids": [1, 2],
                    "finish_reason": "stop",
                    "logprobs": {"token_logprobs": [-0.1 * (i + 1), -0.2 * (i + 1)]},
                }
                for i, p in reversed(list(enumerate(prompts)))
            ]
            payload = json.dumps({"choices": choices}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()


class TestVLLMUtils(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _FakeVLLMHandler.requests_log = []
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeVLLMHandler)
        cls.port = cls.httpd.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        _FakeVLLMHandler.requests_log.clear()
        _FakeVLLMHandler.health_status = 200

    def test_http_json_health_2xx_and_abort(self):
        self.assertEqual(vllm_utils._http_json("GET", f"{self.base_url}/health"), {})
        _FakeVLLMHandler.health_status = 204
        self.assertTrue(vllm_utils.server_is_healthy(self.base_url))
        srv = vllm_utils.VLLMServer(
            model_id="m", host="127.0.0.1", port=self.port, launch_server=False, startup_timeout=5
        )
        srv.start()
        srv.abort()
        self.assertIn(("POST", "/abort_requests", {}), _FakeVLLMHandler.requests_log)

    def test_generate_completions_batches_and_sorts_by_index(self):
        srv = vllm_utils.VLLMServer(
            model_id="test-model",
            host="127.0.0.1",
            port=self.port,
            launch_server=False,
        )
        out = srv.generate_completions(
            prompts=["p0", "p1", "p2"],
            sampling_params={"temperature": 0.7, "max_tokens": 16, "logprobs": 1},
            batch_size=2,
        )
        self.assertEqual([c.text for c in out], ["out:p0", "out:p1", "out:p2"])
        self.assertEqual(out[0].token_ids, [10, 20])
        self.assertEqual(out[0].prompt_token_ids, [1, 2])
        self.assertEqual(out[0].logprobs, [-0.1, -0.2])
        self.assertEqual(out[2].token_ids, [10, 20])

        posts = [req for req in _FakeVLLMHandler.requests_log if req[1] == "/v1/completions"]
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0][2]["prompt"], ["p0", "p1"])
        self.assertEqual(posts[1][2]["prompt"], ["p2"])
        self.assertTrue(posts[0][2]["return_token_ids"])
        self.assertEqual(posts[0][2]["temperature"], 0.7)

    def test_generate_completions_edge_cases(self):
        srv = vllm_utils.VLLMServer(
            model_id="m", host="127.0.0.1", port=self.port, launch_server=False
        )
        with self.assertRaises(ValueError):
            srv.generate_completions(["a"], {}, batch_size=0)
        self.assertEqual(srv.generate_completions([], {}), [])

    def test_launch_vllm_process_cuda_and_metal_argv(self):
        with patch.object(vllm_utils.subprocess, "Popen") as mock_popen:
            vllm_utils.launch_vllm_process(
                model_id="Qwen/Qwen3-1.7B-Base",
                host="127.0.0.1",
                port=8001,
                gpu=2,
                seed=7,
                load_format="auto",
                logging_level="WARNING",
                gpu_memory_utilization=0.85,
                max_model_len=2048,
                max_num_seqs=32,
                prefix_caching=False,
            )
            argv, kwargs = mock_popen.call_args.args[0], mock_popen.call_args.kwargs
            self.assertEqual(
                argv[:5],
                ["vllm", "serve", "Qwen/Qwen3-1.7B-Base", "--served-model-name", "Qwen/Qwen3-1.7B-Base"],
            )
            self.assertIn("--no-enable-prefix-caching", argv)
            self.assertIn("--gpu-memory-utilization", argv)
            self.assertIn("--max-model-len", argv)
            self.assertIn("--max-num-seqs", argv)
            self.assertIn("--weight-transfer-config", argv)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(kwargs["env"]["VLLM_SERVER_DEV_MODE"], "1")
            self.assertEqual(kwargs["env"]["VLLM_LOGGING_LEVEL"], "WARNING")
            self.assertTrue(kwargs["start_new_session"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(vllm_utils.subprocess, "Popen") as mock_popen:
            log_path = os.path.join(tmp, "vllm.log")
            vllm_utils.launch_vllm_process(
                model_id="m",
                host="127.0.0.1",
                port=8002,
                gpu=0,
                seed=0,
                load_format="auto",
                logging_level="INFO",
                device="metal",
                weight_transfer_backend=None,
                executable="/opt/vllm",
                log_file=log_path,
            )
            argv, kwargs = mock_popen.call_args.args[0], mock_popen.call_args.kwargs
            self.assertEqual(argv[0], "/opt/vllm")
            self.assertIn("--enable-prefix-caching", argv)
            self.assertNotIn("--weight-transfer-config", argv)
            self.assertTrue(os.path.exists(log_path))

    def test_poll_health_and_stop_errors(self):
        dead = MagicMock()
        dead.poll.return_value = 137
        with self.assertRaises(RuntimeError):
            vllm_utils.poll_health("http://127.0.0.1:1", dead, timeout=5)

        with self.assertRaises(TimeoutError):
            vllm_utils.poll_health("http://127.0.0.1:1", None, timeout=0)

        srv = vllm_utils.VLLMServer(model_id="m", shutdown_timeout=1)
        proc = MagicMock(pid=424242)
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("vllm", 1), 0]
        srv.process = proc
        with patch.object(vllm_utils, "_signal_process_group") as mock_sig:
            srv.stop()
        self.assertEqual(
            [c.args for c in mock_sig.call_args_list],
            [(424242, signal.SIGTERM), (424242, signal.SIGKILL)],
        )

    def test_weight_sync_cpu_and_cli_status(self):
        import multiprocessing as mp
        import torch

        model = torch.nn.Linear(2, 2)
        version = mp.Value("i", 0)
        ws_keep = vllm_utils.VLLMWeightSync(self.base_url, model, mode="keep")
        self.assertIsNone(ws_keep.engine)
        ws_keep.sync(version)
        self.assertEqual(version.value, 1)
        paths = [p for _, p, _ in _FakeVLLMHandler.requests_log]
        self.assertEqual(paths, ["/pause?mode=keep", "/resume"])

        _FakeVLLMHandler.requests_log.clear()
        ws_wait = vllm_utils.VLLMWeightSync(self.base_url, model, mode="wait")
        ws_wait.sync(version)
        self.assertEqual(version.value, 2)
        paths = [p for _, p, _ in _FakeVLLMHandler.requests_log]
        self.assertEqual(paths, ["/pause?mode=wait", "/reset_prefix_cache", "/resume"])

        self.assertEqual(vllm_utils._main(["--host", "127.0.0.1", "--port", str(self.port), "--status"]), 0)


class TestDrGRPOGraderWrappers(unittest.TestCase):
    def test_r1_zero_reward_fn(self):
        self.assertEqual(
            drgrpo_grader.r1_zero_reward_fn("no tags here", "42"),
            {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0},
        )
        self.assertEqual(
            drgrpo_grader.r1_zero_reward_fn("think </think> <answer> 42 </answer>", 42),
            {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0},
        )
        self.assertEqual(
            drgrpo_grader.r1_zero_reward_fn("think </think> <answer> 7 </answer>", "42"),
            {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0},
        )
        self.assertEqual(
            drgrpo_grader.r1_zero_reward_fn(
                "think </think> <answer> \\boxed{\\frac{1}{2}} </answer>", ["0.5", "2"]
            ),
            {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0},
        )
        self.assertEqual(
            drgrpo_grader.r1_zero_reward_fn(
                "think </think> <answer> \\boxed{unclosed </answer>", "1"
            ),
            {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0},
        )

    def test_question_only_reward_fn(self):
        self.assertEqual(
            drgrpo_grader.question_only_reward_fn("plain 42 without boxed", "42"),
            {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0},
        )
        self.assertEqual(
            drgrpo_grader.question_only_reward_fn("So the answer is \\boxed{42}.", 42),
            {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0},
        )
        self.assertEqual(
            drgrpo_grader.question_only_reward_fn("So the answer is \\boxed{41}.", [42, "43"]),
            {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
