"""
Qwen2 (Qwen2.5) with a KV cache and ragged attention: no padding.
Same module names as HF's Qwen2ForCausalLM -> load_state_dict(hf_model.state_dict()) works as is.

Three attention functions, two kernels (flash-attn on CUDA, a torch version on CPU / MPS):
- attention_training: packed sequences (total, H, D) + cu_seqlens. No cache.
- attention_prefill: the same kernel, on fresh slots + write the K/V into the cache.
- attention_decode: (B, 1) new tokens; each row reads its own cache length.

The model is a plain forward: (input_ids, positions, ctx) -> logits.
ctx: TrainingContext, PrefillContext or DecodeContext.
The caller (trainer, server) builds the positions and the context, and updates the cache lengths.


Partially AI-generated
"""

from dataclasses import dataclass
from itertools import accumulate, pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from jaxtyping import Float, Int
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoConfig  # HF for the config only

# FA3 (H100) first, then FA2. None: torch versions only.
try:
    from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache  # type: ignore
except ImportError:
    try:
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # type: ignore
    except ImportError:
        flash_attn_varlen_func = flash_attn_with_kvcache = None


# ---- KV cache ----
# One cache for all layers (one seqlens, updated once per forward).
# Pre-allocated memory -> Layer i uses k[i], v[i]: [slots, L_max, Hkv, D] (flash-attn layout)
class KVCache:
    def __init__(
        self, n_layers, slots, L_max, n_kv_head, head_dim, device=None, dtype=None
    ):
        self.k = torch.zeros(
            n_layers, slots, L_max, n_kv_head, head_dim, device=device, dtype=dtype
        )
        self.v = torch.zeros_like(self.k)  # (n_layers, slots, L_max, H_kv, D_kv)
        self.seqlens = torch.zeros(slots, dtype=torch.int32, device=device)  # (slots,)
        self.free = list(range(slots))  # indices of the "free" slots

    def alloc(self) -> int:
        # One free slot, empty
        assert self.free, "no free slot"
        slot = self.free.pop()
        self.seqlens[slot] = 0
        return slot

    def release(self, slot: int) -> None:
        self.free.append(slot)


# ---- Attention: training (packed, no cache) ----
# A naive attention version with variable lengths on MPS (meant for debugging the engine locally)
# NOTE: total = the number of tokens in the packed batch (sum of the n lengths)
def _torch_attn_varlen(
    q: Float[Tensor, "total Hq D"],
    k: Float[Tensor, "total Hkv D"],
    v: Float[Tensor, "total Hkv D"],
    cu_seqlens: Int[Tensor, "n+1"],  # noqa
) -> Float[Tensor, "total Hq D"]:

    # One causal SDPA per sequence: each sequence sees only itself, no padding
    outputs = []
    for start, end in pairwise(cu_seqlens.tolist()):
        q_, k_, v_ = (z[start:end].transpose(0, 1) for z in (q, k, v))  # (H, T, D)
        o_ = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, enable_gqa=True)
        outputs.append(o_.transpose(0, 1))
    return torch.cat(outputs)


def attention_training(
    q: Float[Tensor, "total Hq D"],
    k: Float[Tensor, "total Hkv D"],
    v: Float[Tensor, "total Hkv D"],
    cu_seqlens: Int[Tensor, "n+1"],  # noqa
    max_seqlen: int,
) -> Float[Tensor, "total Hq D"]:
    if q.is_cuda and flash_attn_varlen_func is not None:
        o = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
        )
        # NOTE: some FA3 versions also return the lse
        return o[0] if isinstance(o, tuple) else o
    return _torch_attn_varlen(q, k, v, cu_seqlens)


# ---- Attention: sampling -> prefill (packed, fresh slots) ----
# Same kernel as training: each sequence sees only its own tokens (its slots are empty).
# + write the K/V into the cache. Write i: token tok_idx[i] (row of k, v) -> slot slot_idx[i],
# position pos_idx[i]. A prompt with n samples: computed once, written to its n slots.
def attention_prefill(
    q: Float[Tensor, "total Hq D"],
    k: Float[Tensor, "total Hkv D"],
    v: Float[Tensor, "total Hkv D"],
    cu_seqlens: Int[Tensor, "n+1"],  # noqa
    max_seqlen: int,
    k_cache: Float[Tensor, "slots L_max Hkv D"],
    v_cache: Float[Tensor, "slots L_max Hkv D"],
    tok_idx: Int[Tensor, "n_writes"],
    slot_idx: Int[Tensor, "n_writes"],
    pos_idx: Int[Tensor, "n_writes"],
) -> Float[Tensor, "total Hq D"]:
    k_cache[slot_idx, pos_idx] = k[tok_idx]
    v_cache[slot_idx, pos_idx] = v[tok_idx]
    return attention_training(q, k, v, cu_seqlens, max_seqlen)


# ---- Attention: sampling -> decode (kv cache) ----
# Same signature as `flash_attn_with_kvcache` (causal=True).
# Does not update cache_seqlens (as flash-attn)
# A naive version for MPS (meant for debugging the engine locally)
def _torch_attn_with_kvcache(
    q: Float[Tensor, "B Sq Hq D"],
    k_cache: Float[Tensor, "slots L_max Hkv D"],
    v_cache: Float[Tensor, "slots L_max Hkv D"],
    k: Float[Tensor, "B Sq Hkv D"],
    v: Float[Tensor, "B Sq Hkv D"],
    cache_seqlens: Int[Tensor, "B"],
    cache_batch_idx: Int[Tensor, "B"],
) -> Float[Tensor, "B Sq Hq D"]:

    # Positions of the new tokens in each slot: (B, Sq)
    b_idx = cache_batch_idx.unsqueeze(1)
    positions = cache_seqlens.unsqueeze(1) + torch.arange(q.size(1), device=q.device)
    T_kv = int(positions.max()) + 1
    assert T_kv <= k_cache.size(1), "slot full"

    # Update the kv cache in place
    k_cache[b_idx, positions] = k
    v_cache[b_idx, positions] = v

    # Padded up to the longest slot: (B, T_kv, Hkv, D)
    # NOTE: a copy (advanced indexing); the CUDA kernel reads the cache directly
    k_full = k_cache[cache_batch_idx, :T_kv]
    v_full = v_cache[cache_batch_idx, :T_kv]

    # Padding + causal mask (bottom-right): new token i of row b sees keys 0..positions[b, i]
    # (B, Sq, T_kv)
    mask = torch.arange(T_kv, device=q.device) <= positions.unsqueeze(-1)

    q_, k_, v_ = (z.transpose(1, 2) for z in (q, k_full, v_full))  # (B, H, T, D)
    o_ = F.scaled_dot_product_attention(
        q_, k_, v_, attn_mask=mask.unsqueeze(1), enable_gqa=True
    )
    return o_.transpose(1, 2)  # (B, Sq, Hq, D)


def attention_decode(
    q: Float[Tensor, "B Sq Hq D"],
    k_cache: Float[Tensor, "slots L_max Hkv D"],
    v_cache: Float[Tensor, "slots L_max Hkv D"],
    k: Float[Tensor, "B Sq Hkv D"],
    v: Float[Tensor, "B Sq Hkv D"],
    cache_seqlens: Int[Tensor, "B"],
    cache_batch_idx: Int[Tensor, "B"],
) -> Float[Tensor, "B Sq Hq D"]:
    if q.is_cuda and flash_attn_with_kvcache is not None:
        return flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            causal=True,
        )
    return _torch_attn_with_kvcache(
        q, k_cache, v_cache, k, v, cache_seqlens, cache_batch_idx
    )


# ---- Attention context ----
# Allows us to differentiate training (no cache), prefill (same kernel as training but cache)
# and decode (different kernel + cache)
# Bookkeeping is done by the user


@dataclass(slots=True)
class TrainingContext:
    cu_seqlens: Int[Tensor, "n+1"]  # noqa
    max_seqlen: int


@dataclass(slots=True)
class PrefillContext:
    cu_seqlens: Int[Tensor, "n+1"]  # noqa
    max_seqlen: int
    kv_cache: KVCache
    write_idx: tuple[Tensor, Tensor, Tensor]  # (tok_idx, slot_idx, pos_idx)


@dataclass(slots=True)
class DecodeContext:
    kv_cache: KVCache
    seqlens: Int[Tensor, "B"]  # noqa -- cached tokens of each row
    slots: Int[Tensor, "B"]  # noqa -- slot of each row


AttnContext = TrainingContext | PrefillContext | DecodeContext


# ---- Model ----
# NOTE: Build a Qwen model to have full control over KV cache + attention functions.

# Decode step supports continuous batching (variable-length KV cache + ragged attention)
# Continuous batching is experimental in Hugging face and the library uses its own abstraction

# Code below is AI-generated, following HF's semantics


def get_head_dim(config) -> int:
    # Explicit in some configs (e.g. tiny test models), else hidden_size / n_head
    return (
        getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # As HF: normalize in float32, scale in the input dtype
        x_ = x.float()
        x_ = x_ * torch.rsqrt(x_.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x_.to(x.dtype)


def rope(x: Float[Tensor, "... T H D"], cos, sin) -> Float[Tensor, "... T H D"]:
    # HF "rotate_half" layout: pairs (i, i + D/2), not (2i, 2i + 1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx  # its part of the kv cache
        d = config.hidden_size
        self.n_head = config.num_attention_heads
        self.n_kv_head = config.num_key_value_heads
        self.head_dim = get_head_dim(config)
        self.q_proj = nn.Linear(d, self.n_head * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d, self.n_kv_head * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, d, bias=False)

    def forward(
        self,
        x: Float[Tensor, "total d"] | Float[Tensor, "B T d"],
        cos: Tensor,
        sin: Tensor,
        ctx: AttnContext,
    ) -> Float[Tensor, "total d"] | Float[Tensor, "B T d"]:

        # x: packed, or (B, T) for decode
        # output follows similar format

        shape = x.shape[:-1]

        q = self.q_proj(x).view(*shape, self.n_head, self.head_dim)
        k = self.k_proj(x).view(*shape, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(*shape, self.n_kv_head, self.head_dim)
        q, k = rope(q, cos, sin), rope(k, cos, sin)

        # prefill/decode -> The kv cache is updated in place
        match ctx:
            case TrainingContext():
                o = attention_training(q, k, v, ctx.cu_seqlens, ctx.max_seqlen)

            case PrefillContext():
                k_cache = ctx.kv_cache.k[self.layer_idx]
                v_cache = ctx.kv_cache.v[self.layer_idx]
                o = attention_prefill(
                    q,
                    k,
                    v,
                    ctx.cu_seqlens,
                    ctx.max_seqlen,
                    k_cache,
                    v_cache,
                    *ctx.write_idx,
                )

            case DecodeContext():
                k_cache = ctx.kv_cache.k[self.layer_idx]
                v_cache = ctx.kv_cache.v[self.layer_idx]
                o = attention_decode(q, k_cache, v_cache, k, v, ctx.seqlens, ctx.slots)

            case _:
                raise TypeError(f"unknown attention context {type(ctx)}")

        return self.o_proj(o.flatten(-2))


class MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        d, d_ff = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, ctx: AttnContext):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, ctx)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2Model(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # RoPE frequencies (as HF: float32, not saved)
        # device="cpu": a real tensor, also when the model is built on "meta" (from_pretrained)
        head_dim = get_head_dim(config)
        theta = config.rope_parameters["rope_theta"]
        inv_freq = 1.0 / theta ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    # AI-generated
    @classmethod
    def from_pretrained(cls, model_id: str, device=None, dtype=torch.float32):
        # One copy of the weights: the model is built on "meta" (no memory), then the
        # tensors read from the safetensors files become its parameters (assign=True)
        config = AutoConfig.from_pretrained(model_id)
        with torch.device("meta"):
            model = cls(config)

        folder = Path(snapshot_download(model_id, allow_patterns=["*.safetensors"]))
        state_dict = {}
        for file in sorted(folder.glob("*.safetensors")):
            for name, tensor in load_file(file).items():
                state_dict[name] = tensor.to(device=device, dtype=dtype)

        # Tied embeddings: lm_head is not in the files, it is the embedding
        if config.tie_word_embeddings:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
        model.load_state_dict(state_dict, assign=True)
        if (
            config.tie_word_embeddings
        ):  # assign=True made two parameters: tie them again
            model.lm_head.weight = model.model.embed_tokens.weight

        return model.to(device)  # the inv_freq buffer

    def new_kv_cache(self, slots: int, L_max: int, device=None, dtype=None) -> KVCache:
        return KVCache(
            n_layers=self.config.num_hidden_layers,
            slots=slots,
            L_max=L_max,
            n_kv_head=self.config.num_key_value_heads,
            head_dim=get_head_dim(self.config),
            device=device,
            dtype=dtype,
        )

    # input_ids, positions: (total,) packed (training, prefill) or (B, T) (decode)
    # logits_idx: the rows to project with lm_head (e.g. the last token of each prompt).
    #   lm_head is (d, 152k): skip it on the tokens we do not need.
    def forward(
        self,
        input_ids: Int[Tensor, "total"] | Int[Tensor, "B T"],
        positions: Int[Tensor, "total"] | Int[Tensor, "B T"],
        ctx: AttnContext,
        logits_idx: Int[Tensor, "k"] | None = None,
    ) -> Float[Tensor, "total V"] | Float[Tensor, "B T V"] | Float[Tensor, "k V"]:
        x = self.model.embed_tokens(input_ids)

        # RoPE cos / sin: computed in float32, used in the activation dtype (as HF)
        freqs = positions.unsqueeze(-1).float() * self.inv_freq  # type: ignore
        # (..., T, 1, D): broadcast over heads
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(-2)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)

        for layer in self.model.layers:
            x = layer(x, cos, sin, ctx)

        if logits_idx is not None:
            x = x[logits_idx]
        return self.lm_head(self.model.norm(x))


# ---- Packing helper ----
def pack(seqs: list[list[int]], device=None):
    # Token lists -> input_ids (total,), positions (total,), cu_seqlens (n + 1,), max_seqlen
    # cu_seqlens: sequence i = input_ids[cu_seqlens[i] : cu_seqlens[i + 1]]
    # positions restart at 0 for each sequence
    # int32 (flash-attn); max_seqlen as a python int: no GPU sync to read it
    lengths = [len(s) for s in seqs]
    input_ids = torch.tensor([t for s in seqs for t in s], device=device)
    positions = torch.tensor([t for n in lengths for t in range(n)], device=device)
    cu_seqlens = torch.tensor(
        list(accumulate(lengths, initial=0)), dtype=torch.int32, device=device
    )
    return input_ids, positions, cu_seqlens, max(lengths)
