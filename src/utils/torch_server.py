"""
MiniTorchServer: our own continuous batching engine, used like VLLMServer (vllm_utils.py).
The sampler threads call generate_completions (blocking); one engine thread runs the loop.
Model: utils/model.py (Qwen2, slot kv cache, flash-attn on CUDA).

Extension of tutorials/4_continuous_batcher.py, + the tokenizer, EOS and stop strings.

Weight sync trainer -> server (bottom of the file): TorchWeightSync, same use as
VLLMWeightSync (vllm_utils.py), over torch.distributed.
"""

import datetime
import os
import time
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from itertools import pairwise
from queue import Empty, Queue
from threading import Event, Thread

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from transformers import AutoTokenizer, GenerationConfig

from utils.model import DecodeContext, PrefillContext, Qwen2ForCausalLM, pack
from utils.rl_utils import get_log_probs
from utils.vllm_utils import VLLMCompletion


# NOTE: No top-k nor top-v - we'll use vLLM for more advanced use cases
def sample(logits, temperatures, generators):
    # logits: (B, V), temperatures: (B,), generators: one per row, a torch.Generator (the
    # request's seed) or None -> next tokens (B,), their log-probs (B,).
    # Log-probs: raw, before the temperature (as vLLM). Temperature 0: greedy.
    logits = logits.to(torch.float32)  # softmax over 152k logits: float32 (bf16 model)
    is_greedy = temperatures == 0
    probs = (logits / torch.where(is_greedy, 1.0, temperatures).unsqueeze(1)).softmax(
        -1
    )
    next_toks = torch.multinomial(probs, 1).squeeze(1)
    for i, generator in enumerate(generators):  # seeded rows: their own random stream
        if generator is not None:
            next_toks[i] = torch.multinomial(probs[i], 1, generator=generator)
    next_toks = torch.where(is_greedy, logits.argmax(dim=-1), next_toks)

    return next_toks, get_log_probs(logits, next_toks)


@dataclass(slots=True, eq=False)
class Sequence:
    # One sample: a prompt and its response. A prompt with n samples -> n sequences.
    # NOTE: # eq=False: two sequences are equal only if the exact same object
    prompt_ids: list[int]
    temperature: float
    max_tokens: int
    stop_ids: list[int]  # EOS + stop_token_ids
    stop_strs: list[str]
    include_stop_str: bool  # the text keeps the stop string (else: cut before it)
    generator: torch.Generator | None  # the request's seed (None: the global RNG)
    future: Future = field(default_factory=Future)  # set when this sample is done
    slot: int = -1  # its slot in the kv cache, once admitted
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)


# A mini plain python/torcher "server" that replaces vLLM
# We try to keep methods and behavior consistent, in particular, generation is blocking
# and we allow for continuous batching
class MiniTorchServer:
    # NOTE: only the engine thread touches the model, the kv cache and the slots -> no locks.
    def __init__(
        self,
        model: Qwen2ForCausalLM,
        tokenizer,
        slots: int,
        L_max: int,  # prompt + response (vLLM's max_model_len)
        eos_token_ids: list[int] | None = None,  # default: the tokenizer's EOS
        recompute_kv_on_update: bool = False,  # AReaL: True, PipelineRL: False
        # vLLM's pause(mode="wait"): finish the sequences in flight on the old weights,
        # admit no new ones, then load the new weights (sync runs)
        wait_on_update: bool = False,
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.L_max = L_max
        self.eos_token_ids = eos_token_ids or [tokenizer.eos_token_id]
        self.recompute_kv_on_update = recompute_kv_on_update
        self.wait_on_update = wait_on_update

        # vLLM's defaults for the sampling params we implement
        self.default_params = {
            "n": 1,
            "temperature": 1.0,
            "max_tokens": 16,
            "stop": None,  # str or list of str
            "stop_token_ids": None,
            "include_stop_str_in_output": False,
            "seed": None,  # sample k of a prompt: seed + k
        }
        self.NEUTRAL_PARAMS = {
            # vLLM sampling params we do not implement: only their neutral values are accepted
            "top_k": (None, -1, 0),
            "top_p": (None, 1.0),
            "repetition_penalty": (None, 1.0),
        }

        # Type + device
        param = next(model.parameters())
        self.device = param.device
        self.dtype = param.dtype  # also the dtype of the weight sync (TorchWeightSync)
        if self.device.type == "cuda":
            assert param.dtype in (
                torch.bfloat16,
                torch.float16,
            ), "flash-attn: bf16 / fp16"
        self.kv_cache = model.new_kv_cache(slots, L_max, self.device, param.dtype)

        # Shared with the other threads
        self.prompt_queue: Queue[Sequence] = Queue()
        self.abort_signal = Event()
        self.stop_signal = Event()
        self.new_weights = None  # will be state dict, loaded between two steps

        # Weight sync from the trainer process (see init_weight_sync)
        self.policy_version = None  # shared with the trainer (mp.Value)
        self.weights_version = 0  # the version the model holds
        self.sync_src = 0  # the trainer's rank

        # Engine thread only: one thread runs generation (the heavy work offloaded to MPS/CUDA anyways)
        self.active: list[Sequence] = []  # one per used slot
        self.admitted: list[Sequence] = []  # taken from the queue, not prefilled yet
        self.thread = Thread(target=self._generate, daemon=True)

    # Load model + tokenizer from string - similar to vLLM
    @staticmethod
    def _load_model_and_tokenizer(model_id: str, device=None, dtype=torch.float32):
        model = Qwen2ForCausalLM.from_pretrained(model_id, device, dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        return model, tokenizer

    # EOS: the tokenizer's + the generation config's, as vLLM (Qwen2.5-Instruct: <|im_end|>
    # and <|endoftext|>)
    @staticmethod
    def _eos_token_ids(model_id: str, tokenizer) -> list[int]:
        try:
            eos = GenerationConfig.from_pretrained(model_id).eos_token_id
        except OSError:  # no generation_config.json
            eos = None
        eos = eos if isinstance(eos, list) else [] if eos is None else [eos]
        return list(dict.fromkeys([tokenizer.eos_token_id, *eos]))

    @classmethod
    def from_pretrained(cls, model_id: str, device=None, dtype=torch.float32, **kwargs):
        # kwargs: slots, L_max, ... (see __init__)
        model, tokenizer = cls._load_model_and_tokenizer(model_id, device, dtype)
        kwargs.setdefault("eos_token_ids", cls._eos_token_ids(model_id, tokenizer))
        return cls(model, tokenizer, **kwargs)

    # Weights from the trainer process, with torch.distributed (gloo on the Mac, NCCL on GPUs)
    # The process group must exist (init_dist, below). Matches the trainer's TorchWeightSync:
    # check_same_params + the first broadcast_weights, in this (main) thread.
    # Then the engine thread pulls new weights between two steps, when policy_version changes.
    def init_weight_sync(self, policy_version, src: int = 0):
        self.sync_src = src
        check_same_params(self.model, src)
        self.weights_version = broadcast_weights(self.model, -1, src, dtype=self.dtype)
        # Last: the engine thread only pulls once this is set (one thread per collective)
        self.policy_version = policy_version

    # Kept explicit so callers can sync initial weights or drive prefill/decode directly before starting the thread (matches VLLMServer).
    def start(self):
        self.thread.start()

    def stop(self):
        # NOTE: pending calls return with finish_reason="abort"
        self.stop_signal.set()
        self.thread.join()

    def abort(self):
        self.abort_signal.set()

    def update_weights(self, state_dict):
        # Same process only (colocated, eval, tests). Other process: init_weight_sync
        if not self.thread.is_alive():
            self.model.load_state_dict(state_dict)
            return

        # Loaded by the engine thread between two steps. Wait for it, as vLLM's
        # update: the next requests run on the new weights.
        self.new_weights = state_dict
        while self.new_weights is not None and self.thread.is_alive():
            time.sleep(0.001)

    # ---- Sampler threads ----
    # We expect the user to be able to submit prompts from multiple threads
    def generate_completions(
        self, prompts, sampling_params, batch_size=None
    ) -> list[VLLMCompletion]:

        if not self.thread.is_alive():
            raise RuntimeError("MiniTorchServer is not running: call start()")

        # Convert to list if needed
        if isinstance(prompts, str):
            prompts = [prompts]

        # Parsing: vLLM sampling params. A bad request raises here, in the caller
        # AI-generated section
        params = {**self.default_params, **sampling_params}
        n = params["n"]
        unsupported = [
            k for k, ok in self.NEUTRAL_PARAMS.items() if params.get(k) not in ok
        ]
        if n < 1 or unsupported:
            raise ValueError(f"n={n}, unsupported sampling params {unsupported}")

        # The same for all the sequences of this call
        temperature = float(params["temperature"])
        max_tokens = params["max_tokens"]
        stop_ids = [*self.eos_token_ids, *(params["stop_token_ids"] or [])]
        stop_strs = params["stop"] or []
        if isinstance(stop_strs, str):
            stop_strs = [stop_strs]
        include_stop_str = params["include_stop_str_in_output"]
        seed = params["seed"]

        # One sequence per sample: n per prompt (vLLM order: prompt 0's samples first)
        seqs = []
        for prompt in prompts:
            prompt_ids = self.tokenizer.encode(prompt)
            if not 0 < len(prompt_ids) < self.L_max:
                raise ValueError(f"prompt length {len(prompt_ids)}, L_max {self.L_max}")

            for k in range(n):
                generator = None
                if seed is not None:
                    generator = torch.Generator(self.device).manual_seed(seed + k)
                seq = Sequence(
                    prompt_ids,
                    temperature,
                    max_tokens,
                    stop_ids,
                    stop_strs,
                    include_stop_str,
                    generator,
                )
                seqs.append(seq)

        for seq in seqs:
            self.prompt_queue.put(seq)

        # Wait -> If the engine thread stops, raise instead of waiting forever
        futures = [seq.future for seq in seqs]
        while wait(futures, timeout=1.0).not_done:
            if not self.thread.is_alive():
                raise RuntimeError("MiniTorchServer: the engine thread stopped")

        return [future.result() for future in futures]

    # ---- Engine thread ----
    @torch.no_grad()
    def _generate(self):
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)  # NCCL uses the thread's current device

        try:
            while True:
                # =====================================================
                # Single step: abort, weights, decode, admit, release
                if self.abort_signal.is_set():
                    self._abort()

                new_version = (
                    self.policy_version is not None
                    and self.policy_version.value != self.weights_version
                )
                waiting = False
                if self.new_weights is not None or new_version:
                    # wait mode: the sequences in flight finish first
                    waiting = self.wait_on_update and bool(self.active)
                    if not waiting:
                        self._update_weights()

                if self.active:
                    self._decode()

                if not waiting:
                    self._admit()
                self._release_done()

                if self.stop_signal.is_set():
                    break

                # End single step

            # Stopped: the calls still pending return with finish_reason="abort"
            self._abort()

        except Exception as e:
            # The callers raise instead of waiting forever
            pending = self.active + self.admitted
            while not self.prompt_queue.empty():
                pending.append(self.prompt_queue.get_nowait())

            for seq in pending:
                if not seq.future.done():
                    seq.future.set_exception(e)
            raise

    # ---- 1: Abort ----
    def _abort(self):
        # Document the slots that were aborted
        for seq in list(self.active):
            self._finish(seq, finish_reason="abort")

        # Empty the queue -> return empty text
        # (only what is queued now: a call made right after the abort runs normally)
        for _ in range(self.prompt_queue.qsize()):
            seq = self.prompt_queue.get_nowait()
            seq.future.set_result(
                VLLMCompletion("", [], "abort", [], prompt_token_ids=seq.prompt_ids)
            )

        self.abort_signal.clear()

    # ---- 2: Weight update, between two steps ----
    def _update_weights(self):
        if self.new_weights is not None:  # same process
            self.model.load_state_dict(self.new_weights)
            self.new_weights = None  # after the load: update_weights waits for this
        else:
            # Trainer process: join its broadcast (blocking: generation waits)
            self.weights_version = broadcast_weights(
                self.model, -1, self.sync_src, dtype=self.dtype
            )

        # PipelineRL: the kv cache keeps the entries from the old weights
        # AReaL: recompute it. The last token is not in the cache yet (next decode).

        # One packed prefill over all active slots (no sampling)
        if self.recompute_kv_on_update and self.active:
            tokens = [seq.prompt_ids + seq.token_ids[:-1] for seq in self.active]
            self._prefill(tokens, [[seq.slot] for seq in self.active])

    # ---- 3: Decode step: one new token for each active slot ----
    def _decode(self):

        # Unroll sequences
        device = self.device
        slots = torch.tensor(
            [seq.slot for seq in self.active], dtype=torch.int32, device=device
        )  # (slots,)
        last_tokens = torch.tensor(
            [[seq.token_ids[-1]] for seq in self.active], device=device
        )  # (slots, 1)
        temperatures = torch.tensor(
            [seq.temperature for seq in self.active], device=device
        )  # (slots,)
        generators = [seq.generator for seq in self.active]

        # Prepare context + decode
        seqlens = self.kv_cache.seqlens[slots]  # (slots,)
        ctx = DecodeContext(self.kv_cache, seqlens, slots)
        logits = self.model(last_tokens, seqlens.unsqueeze(1), ctx)[:, -1]  # (slots,)
        next_tokens, log_probs = sample(logits, temperatures, generators)
        self.kv_cache.seqlens[slots] += 1  # flash-attn does not update them

        # Add the generated tokens/log probs to our sequence
        # NOTE: tolist() waits for the GPU (one sync per step). Needed: the stop checks and
        # the admission run in python on the CPU. vLLM pays it too (unless async scheduling).
        for seq, token, logprob in zip(
            self.active, next_tokens.tolist(), log_probs.tolist()
        ):
            seq.token_ids.append(token)
            seq.logprobs.append(logprob)

    # ---- 4: Admit new sequences while there are free slots (block only when idle) ----
    def _admit(self):
        self.admitted = []

        # 1. Take new sequences, one slot each
        while self.kv_cache.free:
            try:
                if self.active or self.admitted:
                    # NOTE: get_nowait either returns (or raise a queue.Empty)
                    seq = self.prompt_queue.get_nowait()
                else:
                    seq = self.prompt_queue.get(timeout=0.1)
            except Empty:
                break

            seq.slot = self.kv_cache.alloc()
            self.admitted.append(seq)

        if not self.admitted:
            return

        # 2. Prefill: one packed call for all the admitted sequences
        # Unroll sequence
        prompts = [seq.prompt_ids for seq in self.admitted]  # (n_admitted,)
        slots = [[seq.slot] for seq in self.admitted]  # (n_admitted, 1)
        temperatures = torch.tensor([seq.temperature for seq in self.admitted]).to(
            self.device
        )
        # Prefill and sample
        logits = self._prefill(prompts, slots)
        generators = [seq.generator for seq in self.admitted]
        next_tokens, log_probs = sample(logits, temperatures, generators)

        # 3. Get their first token; they are now active (tolist: see the NOTE in _decode)
        for seq, token, logprob in zip(
            self.admitted, next_tokens.tolist(), log_probs.tolist()
        ):
            seq.token_ids.append(token)
            seq.logprobs.append(logprob)

        self.active += self.admitted
        self.admitted = []

    # Prefill: one packed forward. seqs[i] goes to the (fresh) slots slots_per_seq[i]:
    # computed once, written to each of its slots
    # Returns the logits of the last token of each sequence: (n_seqs, V)
    def _prefill(self, seqs: list[list[int]], slots_per_seq: list[list[int]]):
        input_ids, positions, cu_seqlens, max_seqlen = pack(seqs, self.device)

        # Unroll to create write_idx
        # Write index: token t of sequence i -> each slot of sequence i, at position t
        tok_idx, slot_idx, pos_idx = [], [], []
        for (start, end), slots in zip(pairwise(cu_seqlens.tolist()), slots_per_seq):
            for slot in slots:
                tok_idx += range(start, end)
                slot_idx += [slot] * (end - start)
                pos_idx += range(end - start)

        write_idx = tuple(
            torch.tensor(z, device=self.device) for z in (tok_idx, slot_idx, pos_idx)
        )

        # Forward
        ctx = PrefillContext(cu_seqlens, max_seqlen, self.kv_cache, write_idx)  # type: ignore
        last_tokens = cu_seqlens[1:].long() - 1
        logits = self.model(input_ids, positions, ctx, logits_idx=last_tokens)

        # The new lengths: once, after the forward (flash-attn does not update them)
        for seq, slots in zip(seqs, slots_per_seq):
            self.kv_cache.seqlens[slots] = len(seq)
        return logits

    # ---- 5: Done: free the slot at once ----
    def _release_done(self):
        for seq in list(self.active):

            # Stop string: in the text of the last tokens (a string of k chars spans <= k tokens)
            tail = max((len(x) for x in seq.stop_strs), default=0)
            tail_text = self.tokenizer.decode(seq.token_ids[-tail:]) if tail else ""

            # Stop condition
            stop_condition = seq.token_ids[-1] in seq.stop_ids or any(
                x in tail_text for x in seq.stop_strs
            )
            if stop_condition:
                self._finish(seq, finish_reason="stop")

            # Length condition
            # max_tokens, or prompt + response reached L_max (as vLLM's max_model_len)
            elif len(seq.token_ids) >= seq.max_tokens or (
                len(seq.prompt_ids) + len(seq.token_ids) >= self.L_max
            ):
                self._finish(seq, finish_reason="length")

    def _finish(self, seq: Sequence, finish_reason: str):
        self.active.remove(seq)
        self.kv_cache.release(seq.slot)

        # As vLLM: the text without the special tokens (EOS); token_ids keep them
        text = self.tokenizer.decode(seq.token_ids, skip_special_tokens=True)

        # Stop string: the text ends at it (with it if include_stop_str), as vLLM.
        # token_ids and logprobs keep the whole last token.
        hits = [(text.find(x), x) for x in seq.stop_strs if x in text]
        if finish_reason == "stop" and hits:
            i, stop = min(hits)
            text = text[: i + len(stop)] if seq.include_stop_str else text[:i]
        seq.future.set_result(
            VLLMCompletion(
                text=text,
                token_ids=seq.token_ids,
                finish_reason=finish_reason,
                logprobs=seq.logprobs,
                prompt_token_ids=seq.prompt_ids,
            )
        )


# ---- Weight sync: trainer -> MiniTorchServer in another process ----
# gloo on the Mac (CPU buffers), NCCL on GPUs.
BUCKET_NUMEL = 2**25  # 32M params per broadcast (64 MB in bf16)


def init_dist(rank: int, world_size: int) -> None:
    """Join the process group. Every rank calls this with the same address/port."""
    # setdefault keeps an address/port set by the caller (e.g. two jobs at once)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")  # rank 0's address (same machine)
    os.environ.setdefault("MASTER_PORT", "29500")  # any free port, same on all ranks
    dist.init_process_group(
        backend="nccl" if torch.cuda.is_available() else "gloo",  # NCCL on GPUs
        rank=rank,
        world_size=world_size,
        # 10 min (was 60 s): the trainer waits in the broadcast until the server joins
        timeout=datetime.timedelta(seconds=600),
    )


def make_buckets(
    params: list[torch.nn.Parameter], bucket_numel: int
) -> list[list[torch.nn.Parameter]]:
    """
    Split params into buckets (with less then  bucket_numel elements).
    NOTE: A param larger than bucket_numel gets its own bucket.
    """
    buckets, cur, n = [], [], 0
    for p in params:
        # Over the limit -> add curr and reset it
        if cur and n + p.numel() > bucket_numel:
            buckets.append(cur)
            cur, n = [], 0

        # Add to current
        cur.append(p)
        n += p.numel()

    # Leftover bucket at the end
    if cur:
        buckets.append(cur)
    return buckets


@torch.no_grad()
def broadcast_weights(
    model: torch.nn.Module,
    model_version: int,
    src: int,
    bucket_numel: int = BUCKET_NUMEL,
    group: dist.ProcessGroup | None = None,
    dtype: torch.dtype = torch.bfloat16,  # the dtype sent (both sides must agree)
) -> int:
    """Send params from src to all ranks of the group, bucket by bucket"""
    is_src = dist.get_rank() == src

    # gloo needs CPU tensors, NCCL GPU tensors
    device = (
        "cpu" if dist.get_backend(group) == "gloo" else next(model.parameters()).device
    )

    # Send the model version
    v = torch.tensor([model_version if is_src else -1], device=device)
    dist.broadcast(v, src=src, group=group, async_op=False)

    # Create buckets (references to model params)
    buckets = make_buckets(list(model.parameters()), bucket_numel)

    for bucket in buckets:
        # IMPORTANT NOTE: 1) flatten is a copy.
        # src: flatten all params in a bucket. Not src -> allocate flat buffer
        # the same dtype on both sides (trainer fp32 -> server bf16: sent in dtype)
        if is_src:
            flat = _flatten_dense_tensors(
                [p.detach().to(device, dtype) for p in bucket]
            )
        else:
            numel = sum(p.numel() for p in bucket)
            flat = torch.empty(numel, dtype=dtype, device=device)

        dist.broadcast(flat, src=src, group=group, async_op=False)

        # Unflatten and copy in param (copy_ casts to the param's dtype and device)
        if not is_src:
            for p, new in zip(bucket, _unflatten_dense_tensors(flat, bucket)):
                p.copy_(new)

    return int(v.item())


def check_same_params(model: torch.nn.Module, src: int, group=None) -> None:
    """Once, at init: the same parameter names, shapes and order on both sides.
    broadcast_weights matches the parameters by position only."""
    params = [(name, tuple(p.shape)) for name, p in model.named_parameters()]
    objects = [params]
    dist.broadcast_object_list(objects, src=src, group=group)
    assert objects[0] == params, "trainer and server models have different parameters"


# Trainer side. Same use as VLLMWeightSync (vllm_utils.py): made once by the trainer,
# then sync(policy_version) after each step. The server joins in init_weight_sync and
# between two of its steps (MiniTorchServer).
class TorchWeightSync:
    def __init__(self, model: torch.nn.Module, src: int, dtype: torch.dtype):
        self.model = model
        self.src = src  # the trainer's rank
        self.dtype = dtype  # the server's dtype (sent in it: both sides must agree)
        check_same_params(model, src)
        # First sync: the server starts on our weights
        broadcast_weights(model, 0, src, dtype=dtype)

    def sync(self, policy_version) -> None:
        # Version + 1, then send: the server sees the new version and joins the broadcast.
        # NOTE: unlike vLLM (pause, send, version + 1), the server holds the new weights a
        # bit later: the sampler tags its groups with the server's weights_version.
        with policy_version.get_lock():
            policy_version.value += 1
        broadcast_weights(self.model, policy_version.value, self.src, dtype=self.dtype)
