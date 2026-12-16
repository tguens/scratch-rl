from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from utils.dataset import GSM8KDataset
from utils.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from utils.torch_server import MiniTorchServer
from utils.vllm_utils import VLLMCompletion, VLLMServer


def think_reward_fn(response: str, ground_truth, fast: bool = True) -> dict[str, float]:
    """Grade only the answer after the last </think>. No </think> (the thinking was cut at
    max_tokens): reward 0, also if a \\boxed{} guess is in the thinking."""
    _, sep, answer = response.rpartition("</think>")
    if not sep:
        return {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
    return question_only_reward_fn(answer, ground_truth, fast)

# Prompt presets (`file` defaults to the key in `prompts/<file>.prompt`):
# question_only/steps: chat template + last \boxed{}; r1_zero: plain text + </answer>;
# think / think_strict: chat template ending with "<think>\n" (strict grades only after </think>).
PROMPTS: dict[str, dict[str, Any]] = {
    "question_only": dict(  # noqa
        chat=True, reward_fn=question_only_reward_fn, stop=None
    ),
    "r1_zero": dict(  # noqa
        chat=False, reward_fn=r1_zero_reward_fn, stop=["</answer>"]
    ),
    "think": dict(chat=True, reward_fn=question_only_reward_fn, stop=None, think=True),
    "think_strict": dict(
        chat=True, reward_fn=think_reward_fn, stop=None, think=True, file="think"
    ),
    # steps: the think prompt file, no forced <think> (control), last \boxed{}
    "steps": dict(
        chat=True, reward_fn=question_only_reward_fn, stop=None, file="think"
    ),
}


def start_grade_pool(reward_fn):
    """AI-Generated

    Grade in a child process with a hard timeout. The grader's SIGALRM cannot stop a
    long C-level call (e.g. sympy on a huge power): one answer hung a run (2026-11-09).

    Notes
    -----
    - The child first imports torch, sympy... (~5 s on CUDA, ~11 s on a busy Mac). Wait for
    it here, so that the timeout of a grade covers the grading only. Else a right answer can get 0.
    """
    # To receive reward_fn, the child imports its module. No answer after 120 s: raise an error
    pool = mp.get_context("spawn").Pool(1)
    pool.apply_async(callable, (reward_fn,)).get(120)
    return pool


@dataclass
class SamplerConf:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"  # Or "allenai/OLMo-2-0425-1B"
    prompt: str = "question_only"  # a PROMPTS key (r1_zero: base models)
    seed: int = 2026
    n_steps: int = 5  # train steps; the last eval is at version n_steps

    # --- Shared with the trainer (cf TrainerConf) ---
    group_size: int = 2  # G responses per prompt
    batch_groups: int = 4  # groups per train step
    max_ahead: int = 1  # staleness bound: sampler gate + trainer filter
    max_tokens: int = 300  # response tokens

    # --- Sampler only ---
    n_threads: int = 16  # requests in flight
    eval_size: int = 16  # fixed test questions (~256 on GPUs; 0: no eval)
    eval_every: int = 5  # eval at the versions 0, eval_every, ... and n_steps
    eval_batch_size: int = 512  # prompts per eval request (vLLM: at most 1,024)
    eval_log_size: int = 16  # eval answers logged as text (metrics file, wandb)


# Queued as (version, list[Sample]); version = policy_version at submission.
@dataclass
class Sample:
    prompt_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]  # pi_behav
    reward: float
    updates_spanned: int  # weight updates during the request
    grade_s: float  # grading time


# Rollout loop + eval
class Sampler:

    def __init__(
        self,
        server: VLLMServer | MiniTorchServer,
        tokenizer: PreTrainedTokenizerBase,
        conf: SamplerConf,
        prompt_dataset: GSM8KDataset,
        eval_dataset: GSM8KDataset,
    ):
        self.server = server
        self.tokenizer = tokenizer
        self.conf = conf
        self.prompt_dataset = prompt_dataset
        self.weight_version = 0

        # Eval in this process, on our server (the trainer waits for the result)
        self.eval_prompts, self.eval_qas = eval_dataset.read(conf.eval_size)
        self.eval_versions = set()
        if conf.eval_size > 0:
            self.eval_versions = {
                *range(0, conf.n_steps, conf.eval_every),
                conf.n_steps,
            }

        self.chat = PROMPTS[conf.prompt]["chat"]
        self.think = PROMPTS[conf.prompt].get("think", False)
        self.reward_fn = PROMPTS[conf.prompt]["reward_fn"]
        stop = PROMPTS[conf.prompt]["stop"]
        self.stop_params = (
            # NOTE: we keep the stop string in the text; the token ids and log-probs are the same.
            {"stop": stop, "include_stop_str_in_output": True}
            if stop
            else {}
        )

        self.sampling_params = {
            "n": conf.group_size,
            "temperature": 1.0,
            "max_tokens": conf.max_tokens,
            # No filters: else vLLM uses Qwen's defaults (top_k=20, top_p=0.8,
            # repetition_penalty=1.1), and its raw log-probs are not the sampled policy.
            "top_k": -1,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "logprobs": 0,  # sampled-tokens log-probs
            **self.stop_params,
        }

        self.grade_pool = None  # See method `grade` for why we need this

    # Wrap chat prompts in the tokenizer's chat template (plus "<think>\n" if think=True); plain prompts pass through.
    def _format(self, prompt: str) -> str:
        if not self.chat:
            return prompt
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # think: open the thinking block; the model writes the thinking, </think>, the answer
        return text + "<think>\n" if self.think else text

    def grade(
        self, text: str, answer: str, fast: bool, timeout: int = 10
    ) -> dict[str, float]:
        if self.grade_pool is None:
            self.grade_pool = start_grade_pool(self.reward_fn)
        try:
            # fast=True (rollouts): mathd + sympy
            # fast=False (eval): + math_verify (slower, more recall)
            result = self.grade_pool.apply_async(
                self.reward_fn, (text, answer), {"fast": fast}
            )
            return result.get(timeout)

        except mp.TimeoutError:
            self.grade_pool.terminate()
            self.grade_pool = None
            print(f"GRADE timeout ({timeout}s): reward 0 for answer {text[-200:]!r}")
            # NOTE: If our reward format change, we'll have to update this. Ok for a demo
            return {"reward": 0.0, "format_reward": 0.0, "answer_reward": 0.0}

    # Greedy eval, one answer per question
    def evaluate(
        self, prompts: list[str], qas: list[dict]
    ) -> tuple[float, float, list[dict]]:
        completions = self.server.generate_completions(
            prompts=[self._format(x) for x in prompts],
            sampling_params={
                "n": 1,
                "temperature": 0.0,
                "max_tokens": self.conf.max_tokens,
                **self.stop_params,
            },
            batch_size=self.conf.eval_batch_size,
        )
        # NOTE: we can use fast in training not in eval
        rewards = [
            self.grade(c.text, qa["answer"], fast=False)
            for c, qa in zip(completions, qas)
        ]
        answers = [
            {
                "question": qa["question"],
                "response": c.text,
                "answer": qa["answer"],
                "reward": r["reward"],
            }
            for c, qa, r in zip(completions, qas, rewards)
        ][: self.conf.eval_log_size]
        return (
            sum(r["reward"] for r in rewards) / len(rewards),  # accuracy
            sum(r["format_reward"] for r in rewards) / len(rewards),  # format rate
            answers,
        )

    # The version of the server's weights. vLLM: the trainer's version (it goes up after
    # the transfer). MiniTorchSampler: the engine's.
    def _weights_version(self, policy_version: Synchronized) -> int:
        return policy_version.value

    def _generate(self, prompt: str, seed: int) -> list[VLLMCompletion]:
        return self.server.generate_completions(
            prompts=[prompt], sampling_params={**self.sampling_params, "seed": seed}
        )

    def _check_staleness(self, n_submitted: Synchronized) -> bool:
        # The trainer uses this group at version n_submitted // batch_groups;
        # so we submit only if staleness <= max_ahead.
        with n_submitted.get_lock():
            trained_at = n_submitted.value // self.conf.batch_groups

        # True = OK to submit, not too far ahead
        return trained_at - self.weight_version <= self.conf.max_ahead

    # NOTE: The sampler adds to the queue and updates n_submitted
    #       and only read the policy_version and the stop_event
    #       (at the exception of a failure from one of the worker threads -> triggers stop)
    def __call__(
        self,
        async_queue: ProcessQueue,  # groups -> trainer: (version, list[Sample])
        eval_queue: ProcessQueue,  # evals -> trainer: (version, accuracy, format_rate, eval_s, answers)
        stop_event: Event,
        policy_version: Synchronized,
        n_submitted: Synchronized,
    ) -> None:
        n_threads = self.conf.n_threads
        wait_until_retry = 0.01
        wait_timeout = 0.1

        # One thread per request (one group): it blocks in generate_completions.
        with ThreadPoolExecutor(max_workers=n_threads) as pool:

            # Dict to handle the future objects
            in_flight = {}
            n_sent = 0

            # Always work, until stop signal
            while not stop_event.is_set():

                # The version the server holds (the trainer does the server sync).
                # It tags the groups and triggers the evals.
                self.weight_version = self._weights_version(policy_version)

                # Eval at the eval versions (trainer will wait for the result)
                if self.weight_version in self.eval_versions:
                    self.eval_versions.discard(self.weight_version)
                    t_eval = time.perf_counter()
                    accuracy, format_rate, answers = self.evaluate(
                        self.eval_prompts, self.eval_qas
                    )
                    eval_s = time.perf_counter() - t_eval
                    eval_queue.put(
                        (self.weight_version, accuracy, format_rate, eval_s, answers)
                    )

                # Submit while: 1) a free thread, and 2) not too far ahead
                while len(in_flight) < n_threads and self._check_staleness(n_submitted):

                    # Sample prompt and submit
                    prompt_lst, qas = self.prompt_dataset.read(1)
                    if not prompt_lst:
                        break

                    with n_submitted.get_lock():
                        n_submitted.value += 1

                    # Get prompt + answer
                    prompt = prompt_lst[0]
                    answer = qas[0]["answer"]

                    # vLLM seeds the n samples seed + 0..n-1: space by group_size.
                    seed = self.conf.seed + n_sent * self.conf.group_size
                    future_obj = pool.submit(self._generate, self._format(prompt), seed)
                    n_sent += 1

                    # Tag the version; keep the answer for the reward.
                    in_flight[future_obj] = (self.weight_version, answer)

                # Nothing running (paused, too far ahead, or EOF): try again
                if not in_flight:
                    time.sleep(wait_until_retry)
                    continue

                # Wait for at least one sample, then add the done ones to the queue.
                # Return after at most wait_timeout, even if no request is done: the
                # loop then checks stop_event, the version (eval) and the gate again.
                done, _ = wait(
                    in_flight, timeout=wait_timeout, return_when=FIRST_COMPLETED
                )
                # Never full -> max_ahead bounds the queue
                for future_obj in done:
                    version, answer = in_flight.pop(future_obj)
                    # Weight updates during the request (mode=keep: in-flight updates;
                    # the KV cache keeps entries from older weights). Read up to wait_timeout
                    # after completion: can count one update too many.
                    updates_spanned = policy_version.value - version
                    try:
                        group = []
                        for completion in future_obj.result():
                            t_grade = time.perf_counter()
                            reward = self.grade(completion.text, answer, fast=True)
                            group.append(
                                Sample(
                                    prompt_ids=completion.prompt_token_ids,
                                    token_ids=completion.token_ids,
                                    logprobs=completion.logprobs,
                                    reward=reward["reward"],
                                    updates_spanned=updates_spanned,
                                    grade_s=time.perf_counter() - t_grade,
                                )
                            )
                        async_queue.put((version, group))

                    # A failed request stops everything, not only this thread.
                    except Exception:
                        stop_event.set()
                        raise

            # If stop event - abort the requests in flight
            # Inside the `with`: leaving the pool waits for them.
            self.server.abort()


# vLLM: the server runs in its own process (launched before: utils/vllm_utils.py).
class VLLMSampler(Sampler):
    server: VLLMServer

    def __init__(
        self,
        conf: SamplerConf,
        prompt_dataset: GSM8KDataset,
        eval_dataset: GSM8KDataset,
        host: str,
        port: int,
    ):
        server = VLLMServer(
            model_id=conf.model_id,
            host=host,
            port=port,
            launch_server=False,
            startup_timeout=5,
        )
        try:
            server.start()  # waits until the server answers
        except TimeoutError as exc:
            raise SystemExit(
                f"No server at {server.base_url}. Start utils/vllm_utils.py first; "
                "see docs/SETUP.md."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(conf.model_id)
        super().__init__(server, tokenizer, conf, prompt_dataset, eval_dataset)


# MiniTorchServer: our engine, in this process (one engine thread). Qwen2 models only.
class MiniTorchSampler(Sampler):
    server: MiniTorchServer

    def __init__(
        self,
        conf: SamplerConf,
        prompt_dataset: GSM8KDataset,
        eval_dataset: GSM8KDataset,
        device: str,
        dtype: torch.dtype,  # bf16 on CUDA
        slots: int,  # sequences in flight (kv cache slots)
        L_max: int,  # prompt + response
        recompute_kv_on_update: bool,  # AReaL: True, PipelineRL: False
        wait_on_update: bool,  # sync runs: finish the requests in flight first
    ):
        if device.startswith("cuda"):
            torch.cuda.set_device(device)

        server = MiniTorchServer.from_pretrained(
            conf.model_id,
            device,
            dtype,
            slots=slots,
            L_max=L_max,
            recompute_kv_on_update=recompute_kv_on_update,
            wait_on_update=wait_on_update,
        )
        server.start()
        super().__init__(server, server.tokenizer, conf, prompt_dataset, eval_dataset)

    # TorchWeightSync puts version + 1 before the broadcast: the engine pulls the new
    # weights a step later. Its weights_version is the exact one.
    def _weights_version(self, policy_version: Synchronized) -> int:
        return self.server.weights_version
