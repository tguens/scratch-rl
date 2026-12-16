"""Client, subprocess launcher, and NCCL weight-sync helpers for vLLM servers.

Provides a lightweight HTTP client for a local ``vllm serve`` instance (CUDA or
Apple Silicon Metal), vLLM 0.32 NCCL weight synchronization, and a CLI for
starting, checking, and stopping a standalone server process.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Send an HTTP request with an optional JSON body and decode the response."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body) if body.strip() else {}


@dataclass
class VLLMCompletion:
    """Single completion returned by a vLLM ``/v1/completions`` endpoint."""

    text: str
    token_ids: list[int]
    finish_reason: str | None
    logprobs: list[float] | None = None
    prompt_token_ids: list[int] | None = None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_process_group(pid: int, sig: signal.Signals) -> None:
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def server_is_healthy(base_url: str, timeout: float = 2.0) -> bool:
    """Return True if ``GET {base_url}/health`` responds with HTTP 2xx."""
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def poll_health(
    base_url: str,
    proc: subprocess.Popen[bytes] | None,
    timeout: float,
    poll_interval: float = 0.5,
) -> None:
    """Poll ``{base_url}/health`` until healthy, process exits, or timeout elapses."""
    deadline = time.monotonic() + timeout
    while True:
        if proc is not None:
            returncode = proc.poll()
            if returncode is not None:
                raise RuntimeError(f"vLLM server exited early with code {returncode}")

        remaining = deadline - time.monotonic()
        req_timeout = min(2.0, max(0.1, remaining)) if remaining > 0 else 0.5
        if server_is_healthy(base_url, timeout=req_timeout):
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"vLLM server at {base_url} did not become healthy within {timeout}s"
            )
        time.sleep(min(poll_interval, remaining))


def stop_port_servers(port: int, timeout: float = 30.0) -> bool:
    """Stop any running ``vllm serve`` processes bound to ``port``."""
    try:
        result = subprocess.run(
            ["pgrep", "-f", f"vllm serve .* --port {port}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    self_pid = os.getpid()
    pids = [
        int(line)
        for line in result.stdout.splitlines()
        if line.strip().isdigit() and int(line) != self_pid
    ]
    if not pids:
        return False

    for pid in pids:
        _signal_process_group(pid, signal.SIGTERM)

    deadline = time.monotonic() + timeout
    alive = [pid for pid in pids if _pid_alive(pid)]
    while alive and time.monotonic() < deadline:
        time.sleep(0.2)
        alive = [pid for pid in alive if _pid_alive(pid)]

    for pid in alive:
        _signal_process_group(pid, signal.SIGKILL)

    return True


def launch_vllm_process(
    model_id: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    executable: str = "vllm",
    device: str = "cuda",
    gpu: int = 0,
    dtype: str = "bfloat16",
    gpu_memory_utilization: float = 0.4,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    prefix_caching: bool = True,
    seed: int = 0,
    load_format: str = "auto",
    weight_transfer_backend: str | None = "nccl",
    logging_level: str = "INFO",
    log_file: str | None = None,
) -> subprocess.Popen[bytes]:
    """Spawn a detached ``vllm serve`` subprocess in its own session."""
    cmd = [
        executable,
        "serve",
        model_id,
        "--served-model-name",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        "--seed",
        str(seed),
        "--tensor-parallel-size",
        "1",
        "--load-format",
        load_format,
    ]
    if device in ("cuda", "metal"):
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(max_num_seqs)])
    if weight_transfer_backend is not None:
        cmd.extend(
            ["--weight-transfer-config", json.dumps({"backend": weight_transfer_backend})]
        )

    env = os.environ.copy()
    if device == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["VLLM_LOGGING_LEVEL"] = logging_level

    if log_file is not None:
        log_fh = open(log_file, "ab")
        try:
            return subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

    return subprocess.Popen(cmd, env=env, start_new_session=True)


class VLLMServer:
    """HTTP client and optional lifecycle manager for a ``vllm serve`` server."""

    def __init__(
        self,
        model_id: str,
        host: str = "127.0.0.1",
        port: int = 8000,
        launch_server: bool = False,
        startup_timeout: int = 600,
        shutdown_timeout: int = 30,
        **launch_kwargs: Any,
    ) -> None:
        self.model_id = model_id
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.launch_server = launch_server
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        self._launch_kwargs = launch_kwargs
        self.process: subprocess.Popen[bytes] | None = None
        self._atexit_registered = False

    def start(self) -> None:
        """Optionally launch ``vllm serve`` and wait until ``/health`` is ready."""
        if self.launch_server:
            stop_port_servers(self.port, timeout=self.shutdown_timeout)
            self.process = launch_vllm_process(
                model_id=self.model_id,
                host=self.host,
                port=self.port,
                **self._launch_kwargs,
            )
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True

        try:
            poll_health(self.base_url, self.process, timeout=self.startup_timeout)
        except Exception:
            if self.launch_server:
                self.stop()
            raise

    def stop(self) -> None:
        """Terminate the managed ``vllm serve`` process group if still running."""
        proc = self.process
        self.process = None
        if proc is None or proc.poll() is not None:
            return

        _signal_process_group(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=self.shutdown_timeout)
        except subprocess.TimeoutExpired:
            _signal_process_group(proc.pid, signal.SIGKILL)
            proc.wait()

    def abort(self) -> None:
        """Abort all in-flight generation requests on the server."""
        _http_json("POST", f"{self.base_url}/abort_requests", payload={})

    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict[str, Any],
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]:
        """Generate completions for ``prompts``, optionally chunked by ``batch_size``."""
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if not prompts:
            return []

        step = batch_size if batch_size is not None else len(prompts)
        completions: list[VLLMCompletion] = []
        url = f"{self.base_url}/v1/completions"

        for start_idx in range(0, len(prompts), step):
            chunk = prompts[start_idx : start_idx + step]
            payload = {
                "model": self.model_id,
                "prompt": chunk,
                "return_token_ids": True,
                **sampling_params,
            }
            response = _http_json("POST", url, payload=payload, timeout=3600)
            choices = sorted(response["choices"], key=lambda choice: choice["index"])
            for choice in choices:
                completions.append(
                    VLLMCompletion(
                        text=choice["text"],
                        token_ids=choice.get("token_ids") or [],
                        finish_reason=choice.get("finish_reason"),
                        logprobs=(choice.get("logprobs") or {}).get("token_logprobs"),
                        prompt_token_ids=choice.get("prompt_token_ids"),
                    )
                )

        return completions


def init_weight_sync(base_url: str, policy: torch.nn.Module) -> Any:
    """Initialize a vLLM 0.32 NCCL weight-transfer engine for ``policy``."""
    import torch
    from vllm.distributed.weight_transfer.base import ModuleSource
    from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
    from vllm.distributed.weight_transfer.nccl_engine import (
        NCCLTrainerInitInfo,
        NCCLTrainerWeightTransferEngine,
    )
    from vllm.utils.network_utils import get_ip, get_open_port

    inference_world_size = _http_json(
        "GET", f"{base_url}/get_world_size", timeout=10
    )["world_size"]
    torch.cuda.set_device(next(policy.parameters()).device)

    init_info = NCCLTrainerInitInfo(
        master_address=get_ip(),
        master_port=get_open_port(),
        world_size=inference_world_size + 1,
        rank=0,
    )
    return NCCLTrainerWeightTransferEngine.trainer_init(
        init_info,
        client=HTTPVLLMWeightSyncClient(base_url),
        source=ModuleSource(policy),
    )


class VLLMWeightSync:
    """Pause/sync/resume coordinator for pushing policy weights to vLLM."""

    def __init__(
        self,
        base_url: str,
        model: torch.nn.Module,
        mode: str = "keep",
    ) -> None:
        self.base_url = base_url
        self.mode = mode
        self.engine = (
            init_weight_sync(base_url, model)
            if next(model.parameters()).is_cuda
            else None
        )

    def sync(self, policy_version: Any) -> None:
        """Pause generation, broadcast CUDA weights, bump version, and resume."""
        _http_json("POST", f"{self.base_url}/pause?mode={self.mode}", timeout=600)
        if self.engine is not None:
            import torch

            torch.cuda.synchronize()
            self.engine.send_weights()
        with policy_version.get_lock():
            policy_version.value += 1
        if self.mode != "keep":
            _http_json("POST", f"{self.base_url}/reset_prefix_cache")
        _http_json("POST", f"{self.base_url}/resume")


def _print_log_tail(log_file: str, num_lines: int = 15) -> None:
    path = Path(log_file)
    if not path.is_file():
        return
    tail = path.read_text(encoding="utf-8", errors="replace").splitlines()[-num_lines:]
    if tail:
        print(f"--- Last {len(tail)} lines of {log_file} ---", file=sys.stderr)
        print("\n".join(tail), file=sys.stderr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manage a standalone local vLLM server."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--log-file", default="/tmp/scratch-rl-vllm-metal.log")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--kill", action="store_true")
    return parser.parse_args(argv)


def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base_url = f"http://{args.host}:{args.port}"

    if args.status:
        if server_is_healthy(base_url):
            print(f"vLLM server is running at {base_url}")
            return 0
        print(f"vLLM server is not running at {base_url}")
        return 1

    if args.kill:
        stopped = stop_port_servers(args.port)
        if stopped:
            print(f"Stopped vLLM server(s) on port {args.port}")
        else:
            print(f"No vLLM server found on port {args.port}")
        return 0

    if server_is_healthy(base_url):
        print(f"vLLM server is already running at {base_url}", file=sys.stderr)
        return 1

    if sys.platform == "darwin":
        device = "metal"
        weight_transfer_backend = None
        executable = os.path.expanduser("~/.venv-vllm-metal/bin/vllm")
    else:
        device = "cuda"
        weight_transfer_backend = "nccl"
        executable = "vllm"

    proc = launch_vllm_process(
        model_id=args.model_id,
        host=args.host,
        port=args.port,
        executable=executable,
        device=device,
        gpu=args.gpu,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        prefix_caching=not args.no_prefix_caching,
        weight_transfer_backend=weight_transfer_backend,
        log_file=args.log_file,
    )

    try:
        poll_health(base_url, proc, timeout=args.startup_timeout)
    except (RuntimeError, TimeoutError) as exc:
        print(f"Failed to start vLLM server: {exc}", file=sys.stderr)
        _print_log_tail(args.log_file, num_lines=15)
        return 1

    print(
        f"vLLM server ready at {base_url} (pid={proc.pid}, log={args.log_file})\n"
        f"Stop with: python {sys.argv[0]} --kill --port {args.port}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
