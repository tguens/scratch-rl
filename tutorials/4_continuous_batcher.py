"""
Goal
-----
Build a simple vLLM-like server with continuous batching on the tutorials' model (KV cache with slots).

Data/task
---------
Random sequences, for debugging purposes (avoid tokenizing etc).

Notes
-----
- The sampler threads (3_prompt_feeder.py) call generate_completions; one engine thread
admits new prompts into free slots and decodes all active slots, one token per step.
- The model and its KV cache are in `tutorials_utils.py`. The full version: src/utils/torch_server.py

Command
-------
None yet: this file is there to be read. Its checks are commented out at the end.
"""

from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread

import torch
import torch.nn.functional as F
from torch import nn

from .tutorials_utils import TransformerModel, sample

HIDDEN_DIM = 128


def randn_cache(seq_len, n_layers):
    return [
        (
            torch.randn(seq_len, HIDDEN_DIM),
            torch.randn(seq_len, HIDDEN_DIM),
        )
        for _ in range(n_layers)
    ]


# ---- Mini torch server ----
# Same fields as VLLMCompletion (src/utils/vllm_utils.py)
@dataclass
class Completion:
    text: str
    token_ids: list[int]
    finish_reason: str | None
    logprobs: list[float] | None = None
    prompt_token_ids: list[int] | None = None


class MiniTorchServer:
    # Same use as VLLMServer: the sampler threads call generate_completions (blocking).
    # One engine thread runs the continuous batching loop.
    # NOTE: only the engine thread touches the model, the kv cache and the slots -> no locks.
    def __init__(
        self,
        model: TransformerModel,
        slots: int,
        L_max: int,
        max_n: int,  # max samples per prompt: a group must fit in the free slots
        tokenizer=None,  # None: prompts are lists of token ids
        recompute_kv_on_update: bool = False,  # AReaL: True, PipelineRL: False
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_n = max_n
        self.L_max = L_max
        self.recompute_kv_on_update = recompute_kv_on_update
        self.device = next(model.parameters()).device
        self.kv_cache = model.new_kv_cache(slots, L_max, device=self.device)

        # Shared with the other threads
        self.prompt_queue = Queue()  # (prompt, sampling_params, future)
        self.abort_signal = Event()
        self.stop_signal = Event()
        self.new_weights = None  # state dict, loaded between two steps

        # Engine thread only
        # slot -> dict(future, outputs, j, prompt_ids, params, token_ids, logprobs)
        self.active = {}
        self.thread = Thread(target=self._generate, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.abort_signal.set()  # pending calls return with finish_reason="abort"
        self.stop_signal.set()
        self.thread.join()

    def abort(self):
        self.abort_signal.set()

    def update_weights(self, state_dict):
        self.new_weights = state_dict

    # ---- Sampler threads ----
    def generate_completions(self, prompts, sampling_params, batch_size=None):
        # One future per prompt: set when its n samples are done
        futures = [Future() for _ in prompts]
        for prompt, future in zip(prompts, futures):
            self.prompt_queue.put((prompt, sampling_params, future))

        # vLLM order: the n samples of prompt 0, then prompt 1, ...
        return [c for f in futures for c in f.result()]

    # ---- Engine thread ----
    def _generate(self):
        try:
            with torch.no_grad():  # grad mode is per thread
                while True:
                    self._step()
                    if self.stop_signal.is_set():
                        break

        except Exception as e:
            # The callers raise instead of waiting forever
            futures = [s["future"] for s in self.active.values()]
            while not self.prompt_queue.empty():
                futures.append(
                    self.prompt_queue.get_nowait()[2]
                )  # TODO: WHat is the second element here ?
            for f in futures:
                if not f.done():
                    f.set_exception(e)
            raise

    def _step(self):
        pad_token_id = self.model.pad_token_id

        # ---- Abort: everything in flight and in the queue ----
        if self.abort_signal.is_set():
            for slot in list(self.active):
                self._finish(slot, "abort")

            while not self.prompt_queue.empty():
                _, params, future = self.prompt_queue.get_nowait()
                future.set_result(
                    [Completion("", [], "abort") for _ in range(params.get("n", 1))]
                )
            self.abort_signal.clear()

        # ---- Weight update, between two steps ----
        if self.new_weights is not None:
            weights, self.new_weights = self.new_weights, None
            self.model.load_state_dict(weights)

            # PipelineRL: the kv cache keeps the entries from the old weights
            # AReaL: recompute it. The last token is not in the cache yet (next decode).
            if self.recompute_kv_on_update:
                for slot, s in self.active.items():
                    slots = torch.tensor([slot], dtype=torch.int32, device=self.device)
                    self.kv_cache.seqlens[slots] = 0
                    ids = s["prompt_ids"] + s["token_ids"][:-1]
                    self.model(
                        torch.tensor([ids], device=self.device), self.kv_cache, slots
                    )

        # ---- Decode: one new token for each active slot ----
        if self.active:
            seqs = list(self.active.values())
            slots = torch.tensor(
                list(self.active), dtype=torch.int32, device=self.device
            )
            last_toks = torch.tensor(
                [[s["token_ids"][-1]] for s in seqs], device=self.device
            )
            temperatures = torch.tensor(
                [s["params"].get("temperature", 1.0) for s in seqs], device=self.device
            )

            logits = self.model(last_toks, self.kv_cache, slots)[:, -1]
            next_toks, log_probs = sample(logits, temperatures, pad_token_id)

            for s, tok, lp in zip(seqs, next_toks.tolist(), log_probs.tolist()):
                s["token_ids"].append(tok)
                s["logprobs"].append(lp)

        # ---- Admit new prompts while a group fits (block only when idle) ----
        while len(self.kv_cache.free) >= self.max_n:
            try:
                if self.active:
                    prompt, params, future = self.prompt_queue.get_nowait()
                else:
                    prompt, params, future = self.prompt_queue.get(timeout=0.1)
            except Empty:
                break

            n = params.get("n", 1)
            ids = self.tokenizer.encode(prompt) if self.tokenizer else list(prompt)
            if n > self.max_n or len(ids) > self.L_max:
                future.set_exception(
                    ValueError(f"n={n} or prompt length {len(ids)} too large")
                )
                continue

            # Prefill: the n samples of a prompt in one dense call (n, T)
            slots = self.kv_cache.alloc(n)
            prompt_toks = torch.tensor([ids], device=self.device).expand(n, -1)
            temperatures = torch.full(
                (n,), params.get("temperature", 1.0), device=self.device
            )

            logits = self.model(prompt_toks, self.kv_cache, slots)[:, -1]
            next_toks, log_probs = sample(logits, temperatures, pad_token_id)

            outputs = [None] * n  # shared by the n slots of the prompt
            for j, (slot, tok, lp) in enumerate(
                zip(slots.tolist(), next_toks.tolist(), log_probs.tolist())
            ):
                self.active[slot] = dict(  # noqa
                    future=future,
                    outputs=outputs,
                    j=j,
                    prompt_ids=ids,
                    params=params,
                    token_ids=[tok],
                    logprobs=[lp],
                )

        # ---- Done: free the slot at once ----
        for slot, s in list(self.active.items()):
            stop_ids = s["params"].get("stop_token_ids") or []
            if self.tokenizer is not None:
                stop_ids = [*stop_ids, self.tokenizer.eos_token_id]

            if s["token_ids"][-1] in stop_ids:
                self._finish(slot, "stop")

            # max_tokens, or the slot is full: the next decode writes at L_max
            elif len(s["token_ids"]) >= s["params"].get("max_tokens", 16) or (
                len(s["prompt_ids"]) + len(s["token_ids"]) > self.L_max
            ):
                self._finish(slot, "length")

    def _finish(self, slot, finish_reason):
        s = self.active.pop(slot)
        self.kv_cache.release(torch.tensor([slot]))

        text = self.tokenizer.decode(s["token_ids"]) if self.tokenizer else ""
        s["outputs"][s["j"]] = Completion(
            text, s["token_ids"], finish_reason, s["logprobs"], s["prompt_ids"]
        )

        # The prompt is done when its n samples are done
        if None not in s["outputs"]:
            s["future"].set_result(s["outputs"])


# ---> TODO: Replace all of this with one single function <---
# Checks: the cache path must give the logits of a full forward (no cache).
# def check_kv_cache(device="cpu", atol=1e-4):
#     torch.manual_seed(0)
#     model = TransformerModel(
#         V=VOCAB_SIZE,
#         d_model=HIDDEN_DIM,
#         nhead=4,
#         num_layers=4,
#         pad_token_id=VOCAB_SIZE - 1,
#         norm_layer="rmsnorm",
#         is_prenorm=True,
#     ).to(device)
#     model.eval()
#     seqs = [torch.randint(VOCAB_SIZE - 1, (L,), device=device) for L in (12, 7, 15)]
#     full = [model(s[None])[0] for s in seqs]  # (T, V) per sequence, no cache
#     err = lambda a, b: (a - b).abs().max().item()

#     # 1) Prefill (prompts of different lengths, one at a time), then batched decode,
#     #    with non-contiguous slots and stale data in a reused slot.
#     cache = model.new_kv_cache(slots=6, L_max=16, device=device)
#     cache.k.normal_(), cache.v.normal_()  # garbage: must never be read
#     cache.alloc(2)  # slots 5, 4 taken: the next ones are not 0, 1, 2
#     slots = cache.alloc(3)
#     n_prompt = 5
#     logits = [
#         model(s[None, :n_prompt], cache, slots[i : i + 1])[0]
#         for i, s in enumerate(seqs)
#     ]
#     worst = max(err(lg, f[:n_prompt]) for lg, f in zip(logits, full))
#     for t in range(n_prompt, 7):  # all 3 rows decode together up to the shortest length
#         step = model(
#             torch.stack([s[t : t + 1] for s in seqs]), cache, slots
#         )  # (3, 1, V)
#         worst = max(worst, *(err(step[i, 0], f[t]) for i, f in enumerate(full)))
#     assert cache.seqlens[slots].tolist() == [7, 7, 7], cache.seqlens
#     print(f"prefill + batched decode, slots {slots.tolist()}: max diff {worst:.2e}")
#     assert worst < atol

#     # 2) Release a slot, reuse it for another sequence; the others go on decoding.
#     cache.release(slots[1:2])
#     s_new = cache.alloc(1)
#     assert s_new.item() == slots[1].item()
#     seq_new = torch.randint(VOCAB_SIZE - 1, (10,), device=device)
#     full_new = model(seq_new[None])[0]
#     worst = err(model(seq_new[None, :9], cache, s_new)[0], full_new[:9])
#     rows, both = [seqs[0], seq_new], torch.cat([slots[:1], s_new])
#     pos = cache.seqlens[both].tolist()  # [7, 9]: different lengths in one decode step
#     step = model(torch.stack([r[p : p + 1] for r, p in zip(rows, pos)]), cache, both)
#     worst = max(worst, err(step[0, 0], full[0][7]), err(step[1, 0], full_new[9]))
#     print(f"slot reuse + decode at lengths {pos}: max diff {worst:.2e}")
#     assert worst < atol

#     # 3) Prefill in chunks (Sq > 1 on a non-empty slot: bottom-right causal mask),
#     #    and a dense prefill of a group (G copies of one prompt, as in GRPO).
#     cache = model.new_kv_cache(slots=4, L_max=16, device=device)
#     slot = cache.alloc(1)
#     s = seqs[2]
#     chunks = [
#         model(s[None, a:b], cache, slot)[0] for a, b in ((0, 6), (6, 11), (11, 15))
#     ]
#     worst = err(torch.cat(chunks), full[2])
#     group = cache.alloc(3)
#     g = model(s[None, :8].expand(3, 8), cache, group)  # (3, 8, V)
#     worst = max(worst, err(g, full[2][:8].expand(3, -1, -1)))
#     print(f"chunked prefill + group prefill: max diff {worst:.2e}")
#     assert worst < atol

#     # 4) A full slot fails loudly (L_max = 16).
#     try:
#         model(s[None], cache, slot)  # 15 + 15 > 16
#         raise RuntimeError("expected a full-slot error")
#     except AssertionError as e:
#         print(f"full slot: {e}")
#     print(f"OK ({device})")


# def toy_model(device, seed=0):
#     torch.manual_seed(seed)
#     model = TransformerModel(
#         V=VOCAB_SIZE,
#         d_model=HIDDEN_DIM,
#         nhead=4,
#         num_layers=4,
#         pad_token_id=VOCAB_SIZE - 1,
#         norm_layer="rmsnorm",
#         is_prenorm=True,
#     )
#     return model.to(device).eval()


# def full_log_probs(model, prompt_ids, token_ids):
#     # No cache: log-probs of every next token, PAD masked as in sample(). (T_gen, V)
#     ids = torch.tensor([prompt_ids + token_ids], device=next(model.parameters()).device)
#     logits = model(ids)[0, len(prompt_ids) - 1 : -1]
#     logits[:, model.pad_token_id] = -float("inf")
#     return logits.log_softmax(dim=-1)


# # Checks: many threads call the server at once; the outputs must match a full forward.
# def check_server(device="cpu", atol=1e-4):
#     from concurrent.futures import ThreadPoolExecutor

#     model = toy_model(device)
#     rand_prompt = lambda: torch.randint(
#         VOCAB_SIZE - 1, (int(torch.randint(3, 12, ())),)
#     ).tolist()

#     # 1) Greedy: tokens = the argmax of a full forward. 6 slots < 24 sequences: queueing + slot reuse.
#     #    L_max = 20: some samples stop because their slot is full.
#     server = MiniTorchServer(model, slots=6, L_max=20, max_n=3)
#     server.start()

#     # 8 calls of 2 prompts, n = 1 or 3
#     jobs = [
#         (
#             dict(n=1 + 2 * (i % 2), temperature=0, max_tokens=4 + i),
#             [rand_prompt(), rand_prompt()],
#         )
#         for i in range(8)
#     ]
#     with ThreadPoolExecutor(4) as pool:
#         results = list(
#             pool.map(lambda j: server.generate_completions(j[1], j[0]), jobs)
#         )

#     worst = 0.0
#     for (params, prompts), comps in zip(jobs, results):
#         assert len(comps) == len(prompts) * params["n"]
#         for k, c in enumerate(comps):
#             assert c.prompt_token_ids == prompts[k // params["n"]]  # vLLM order
#             lp = full_log_probs(model, c.prompt_token_ids, c.token_ids)
#             assert c.token_ids == lp.argmax(dim=-1).tolist()
#             n_max = min(params["max_tokens"], 20 - len(c.prompt_token_ids) + 1)
#             assert len(c.token_ids) == n_max and c.finish_reason == "length"
#             ref = lp.gather(1, torch.tensor(c.token_ids, device=device)[:, None])[:, 0]
#             worst = max(
#                 worst,
#                 (torch.tensor(c.logprobs, device=device) - ref).abs().max().item(),
#             )
#     print(
#         f"greedy, 8 calls from 4 threads: tokens match, logprobs max diff {worst:.2e}"
#     )
#     assert worst < atol

#     # 2) Sampling (temperature 1): the logprobs = those of a full forward on the sampled tokens
#     with ThreadPoolExecutor(4) as pool:
#         params = dict(n=3, temperature=1.0, max_tokens=12)
#         results = list(
#             pool.map(
#                 lambda _: server.generate_completions([rand_prompt()], params), range(8)
#             )
#         )

#     worst = 0.0
#     for c in (c for comps in results for c in comps):
#         lp = full_log_probs(model, c.prompt_token_ids, c.token_ids)
#         ref = lp.gather(1, torch.tensor(c.token_ids, device=device)[:, None])[:, 0]
#         worst = max(
#             worst, (torch.tensor(c.logprobs, device=device) - ref).abs().max().item()
#         )
#     print(f"sampling, 8 groups of 3: logprobs max diff {worst:.2e}")
#     assert worst < atol
#     server.stop()

#     # 3) Abort: the calls in flight and in the queue return with finish_reason="abort"
#     server = MiniTorchServer(model, slots=6, L_max=4096, max_n=3)
#     server.start()
#     with ThreadPoolExecutor(4) as pool:
#         params = dict(n=3, temperature=1.0, max_tokens=4096)
#         futures = [
#             pool.submit(server.generate_completions, [rand_prompt()], params)
#             for _ in range(4)
#         ]
#         time.sleep(0.3)
#         server.abort()
#         reasons = [c.finish_reason for f in futures for c in f.result()]
#     print(f"abort: finish reasons {set(reasons)}")
#     assert set(reasons) == {"abort"}
#     server.stop()

#     # 4) Weight update during generation (greedy). Before: tokens of model A. After:
#     #    recompute -> exactly the tokens of model B (full forward); keep -> stale kv cache.
#     new_model = toy_model(device, seed=1)
#     for recompute in (True, False):
#         server = MiniTorchServer(
#             toy_model(device),
#             slots=2,
#             L_max=512,
#             max_n=1,
#             recompute_kv_on_update=recompute,
#         )
#         server.start()
#         with ThreadPoolExecutor(1) as pool:
#             params = dict(n=1, temperature=0, max_tokens=400)
#             future = pool.submit(server.generate_completions, [rand_prompt()], params)
#             time.sleep(0.2)
#             server.update_weights(new_model.state_dict())
#             c = future.result()[0]
#         server.stop()

#         a = (
#             full_log_probs(model, c.prompt_token_ids, c.token_ids)
#             .argmax(dim=-1)
#             .tolist()
#         )
#         b = (
#             full_log_probs(new_model, c.prompt_token_ids, c.token_ids)
#             .argmax(dim=-1)
#             .tolist()
#         )
#         toks = c.token_ids
#         k = next(i for i in range(len(toks) + 1) if i == len(toks) or toks[i] != a[i])
#         assert 0 < k < len(toks), f"update not during generation (k={k})"
#         match_b = sum(t == bi for t, bi in zip(toks[k:], b[k:])) / (len(toks) - k)
#         print(
#             f"update at token {k}, recompute={recompute}: {match_b:.0%} of later tokens = model B"
#         )
#         if recompute:
#             assert match_b == 1.0

#     print(f"OK server ({device})")


# # `decode_step`` simply takes as input the the KV cache and returns the log probs + updates the KV cache
# # len(kv_cache) = batch_size where each kv_cache[0][i] corresponds to layer i KV tensors -> tuple of shape
# # NOTE: kv cache is updated in plac
# def naive_decode_step(x, kv_cache: list[list[tuple[torch.Tensor, torch.Tensor]]]):
#     is_causal = False  # need no masking at decode
#     VOCAB_SIZE = 100
#     embed_fn = nn.Embedding(VOCAB_SIZE, HIDDEN_DIM)
#     Q_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
#     K_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
#     V_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
#     out_proj = nn.Linear(HIDDEN_DIM, VOCAB_SIZE)

#     new_q, new_k, new_v = Q_proj(x), K_proj(x), V_proj(x)

#     # batch_size x n_layers
#     all_os = []

#     # Extract KV cache, update it and compute results
#     for i_batch in range(len(kv_cache)):
#         for i_layer in range(len(kv_cache[i_batch])):
#             k = torch.cat(
#                 (kv_cache[i_batch][i_layer][0], new_k[i_batch].unsqueeze(0)), dim=0
#             )
#             v = torch.cat(
#                 (kv_cache[i_batch][i_layer][1], new_v[i_batch].unsqueeze(0)), dim=0
#             )
#             q = new_q[i_batch].unsqueeze(0)
#             kv_cache[i_batch][i_layer] = (k, v)

#             o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

#         # the last hidden layer is projected
#         # the other outputs are not used in this toy example
#         all_os.append(out_proj(o))

#     all_os = torch.cat(all_os)

#     return all_os, kv_cache


# def naive_decode_exmaple():
#     kv_cache = [
#         randn_cache(5, 4),
#         randn_cache(7, 4),
#     ]

#     x = torch.randn(2, HIDDEN_DIM)
#     o, _ = naive_decode_step(x, kv_cache)
#     print("O", o.shape)
#     for i_batch in range(len(kv_cache)):
#         for i_layer in range(len(kv_cache[i_batch])):
#             print(
#                 i_batch,
#                 i_layer,
#                 kv_cache[i_batch][i_layer][0].shape,
#                 kv_cache[i_batch][i_layer][1].shape,
#             )


# if __name__ == "__main__":  # FIX
#     # naive_decode_exmaple()
#     with torch.no_grad():
#         check_kv_cache("cpu")
#         check_server("cpu")
#         if torch.backends.mps.is_available():
#             check_kv_cache("mps")
#             check_server("mps")
