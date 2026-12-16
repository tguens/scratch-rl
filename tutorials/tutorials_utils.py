"""
Shared by the tutorials: the toy task (data, reward), the model with a KV cache, generation,
and the torch.distributed weight sync.
"""
import datetime
import math
import os
from dataclasses import dataclass, field
from multiprocessing.sharedctypes import Synchronized
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor, nn

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class DataConf:
    """Task, tokens, model: shared by pre-training and post-training"""

    V: int = 100
    SHIFT: int = 27
    T_MAX: int = 100  # Pareto lengths are clamped to T_MAX
    PROMPT_LEN: int = 2  # [T, X0]
    PARETO_SCALE: float = 10
    PARETO_ALPHA: float = 2  # RL distribution shift: change only this
    BUCKET_NUMEL: int = 2**20
    MODEL_KWARGS: dict = field(
        default_factory=lambda: {"d_model": 64, "nhead": 4, "num_layers": 3}
    )

    def __post_init__(self) -> None:
        # Derived -> stay consistent when a field above changes
        self.N_IDS = max(self.V, self.T_MAX + 1)  # values and lengths share ids
        self.PAD_TOKEN = self.N_IDS
        self.EOS_TOKEN = self.N_IDS + 1
        self.VOCAB_SIZE = self.N_IDS + 2
        self.MAX_LEN = self.T_MAX + 3  # prompt + T_MAX values + EOS
        self.EVAL_BUCKETS = [(10, 14), (15, 20), (21, 40), (41, self.T_MAX)]


# ---- Toy task ----
class ToyDataset:
    """Sequences [T, X0 | X1, ..., X_T, EOS] with X_k = (X0 + k * SHIFT) % V.
    The prompt [T, X0] gives the answer length T and the first value X0.
    Pre-training: full sequences. Post-training: prompts, and the answers for the reward.
    """

    def __init__(self, data_cfg: DataConf) -> None:
        self.cfg = data_cfg

    def prompts(self, batch_size: int) -> Int[Tensor, "B 2"]:
        """Prompts [T, X0]: T ~ Pareto (long tail) clamped to T_MAX, X0 ~ Uniform(V)."""
        cfg = self.cfg
        t_dist = torch.distributions.Pareto(
            scale=cfg.PARETO_SCALE, alpha=cfg.PARETO_ALPHA
        )
        ts = t_dist.sample((batch_size,)).long().clamp(max=cfg.T_MAX)  # type: ignore
        x0 = torch.randint(cfg.V, (batch_size,))
        return torch.stack([ts, x0], dim=1)  # shape [batch_size, 2]

    def ground_truth(self, tokens: Int[Tensor, "B L"]) -> Int[Tensor, "B L"]:
        """Expected sequences for the prompts in tokens[:, :PROMPT_LEN], same width as tokens:
        [T, X0, X1, ..., X_T, EOS, PAD, ...]."""
        cfg = self.cfg
        ts = tokens[:, :1]
        cols = torch.arange(tokens.shape[1], device=tokens.device)
        #  -> column j holds X_{j-1}
        target = (tokens[:, 1:2] + (cols - 1) * cfg.SHIFT) % cfg.V
        target = torch.where(cols == ts + 2, cfg.EOS_TOKEN, target)  # Stop at EOS
        target = torch.where(cols > ts + 2, cfg.PAD_TOKEN, target)  # Add PAD
        target[:, : cfg.PROMPT_LEN] = tokens[:, : cfg.PROMPT_LEN]
        return target

    def sequences(self, batch_size: int) -> Int[Tensor, "B L"]:
        """Pre-training data: full sequences, right padded to the longest one."""
        prompts = self.prompts(batch_size)
        width = int(prompts[:, 0].max()) + 3  # prompt + T values + EOS
        tokens = torch.zeros(batch_size, width, dtype=torch.long)
        tokens[:, : self.cfg.PROMPT_LEN] = prompts
        return self.ground_truth(tokens)


@torch.no_grad()
def compute_reward(
    preds: torch.Tensor, oracle_preds: torch.Tensor, window: int
) -> torch.Tensor:
    """1.0 if preds match oracle_preds on the EOS (index T + 2) and the `window` tokens before it.
    preds, oracle_preds: (B, L), same shape, right padded with PAD.
    window=1: X_T + EOS. window >= MAX_LEN: exact match of the whole sequence.
    """
    # Credits to Claude for shortening this to a few lines only
    eos_idx = oracle_preds[:, :1] + 2  # (B, 1) expected EOS index: T + 2
    cols = torch.arange(preds.shape[1], device=preds.device)
    checked = (cols >= eos_idx - window) & (cols <= eos_idx)  # (B, L)
    match = ((preds == oracle_preds) | ~checked).all(dim=1)
    in_range = eos_idx[:, 0] < preds.shape[1]  # else the EOS column is missing
    return (match & in_range).float()


# ---- Model with a KV cache (from 2_continuous_batcher) ----
# One cache for all layers (one seqlens, incremented once per forward).
# Pre-allocated K/V -> Layer i uses k[i], v[i]: [slots, L_max, H, D] (flash-attn layout)
class KVCache:
    def __init__(
        self, n_layers, slots, L_max, n_head, head_dim, device=None, dtype=None
    ):
        self.k = torch.zeros(
            n_layers, slots, L_max, n_head, head_dim, device=device, dtype=dtype
        )
        self.v = torch.zeros_like(self.k)
        self.seqlens = torch.zeros(slots, dtype=torch.int32, device=device)
        self.free = list(range(slots))

    def alloc(self, n: int) -> Int[Tensor, "n"]: # noqa
        assert n <= len(self.free), f"{n} slots asked, {len(self.free)} free"
        device = self.seqlens.device

        slots = torch.tensor([self.free.pop() for _ in range(n)], dtype=torch.int32).to(
            device
        )
        self.seqlens[slots] = 0
        return slots

    def release(self, slots: Int[Tensor, "n"]) -> None: # noqa
        self.free.extend(slots.tolist())


# Use the same signature as the `flash_attn_with_kvcache` (causal=True)
# Does not update cache_seqlens (as flash-attn)
def mps_attn_with_kvcache(
    q: Float[Tensor, "B Sq Hq D"],
    k_cache: Float[Tensor, "slots L_max Hkv D"],
    v_cache: Float[Tensor, "slots L_max Hkv D"],
    k: Float[Tensor, "B Sq Hkv D"],
    v: Float[Tensor, "B Sq Hkv D"],
    cache_seqlens: Int[Tensor, "B"], # noqa
    cache_batch_idx: Int[Tensor, "B"], # noqa
) -> Float[Tensor, "B Sq Hq D"]:

    # Positions of the new tokens in each slot: (B, Sq)
    b_idx = cache_batch_idx.unsqueeze(1)
    positions = cache_seqlens.unsqueeze(1) + torch.arange(q.size(1), device=q.device)
    T_kv = int(positions.max()) + 1
    assert T_kv <= k_cache.size(1), "slot full"

    # Update the kv cache in place
    k_cache[b_idx, positions] = k
    v_cache[b_idx, positions] = v

    # NOTE: We are making a copy here which we shouldn't need to.
    #       It shouldn't matter with real CUDA version.
    # Padded up to the longest slot: (B, T_kv, Hkv, D)
    k_full = k_cache[cache_batch_idx, :T_kv]
    v_full = v_cache[cache_batch_idx, :T_kv]

    # Padding + causal mask (bottom-right): new token i of row b sees keys 0..positions[b, i]
    # In cuda versions -> not needed
    # (B, Sq, T_kv)
    mask = torch.arange(T_kv, device=q.device) <= positions.unsqueeze(-1)

    q_, k_, v_ = (z.transpose(1, 2) for z in (q, k_full, v_full))  # (B, H, T, D)
    o_ = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask.unsqueeze(1))

    return o_.transpose(1, 2)  # (B, Sq, Hq, D)


class MHA(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        assert d_model % n_head == 0
        self.Q_proj = nn.Linear(d_model, d_model)
        self.K_proj = nn.Linear(d_model, d_model)
        self.V_proj = nn.Linear(d_model, d_model)
        self.O_proj = nn.Linear(d_model, d_model)
        self.n_head = n_head

    def forward(
        self,
        x: Float[Tensor, "B T d_model"],
        kv_cache: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Float[Tensor, "B T d_model"]:

        # Note that the KV cache is updated in-place

        # ---------- Projections  -------------
        B, T, _ = x.shape
        q, k, v = (
            W(x).view(B, T, self.n_head, -1)
            for W in (self.Q_proj, self.K_proj, self.V_proj)
        )  # (B, T, n_head, D)

        # ---------- Attention  -------------
        if kv_cache is None:
            q, k, v = (z.transpose(1, 2) for z in (q, k, v))  # (B, n_head, T, D)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)

        else:  # prefill (T = prompt) and decode (T = 1): same call, cache updated in place
            k_cache, v_cache, cache_seqlens, cache_batch_idx = kv_cache
            o = mps_attn_with_kvcache(
                q, k_cache, v_cache, k, v, cache_seqlens, cache_batch_idx
            )
        return self.O_proj(o.flatten(2))  # (B, T, n_head * D)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positions. start [B]: position of the first token of each row."""

    def __init__(self, base: float = 10_000.0):
        super().__init__()
        self.base = base

    def forward(
        self, x: Float[Tensor, "B T d_model"], start: Int[Tensor, "B"] | None = None # noqa
    ) -> Float[Tensor, "B T d_model"]:
        B, T, d = x.shape
        # float32: bf16 cannot hold positions above 256 exactly
        positions = torch.arange(T, device=x.device, dtype=torch.float32).expand(B, T)
        if start is not None:
            positions = positions + start.unsqueeze(1)
        positions = positions.unsqueeze(-1)  # (B, T, 1)
        frequencies = torch.exp(
            torch.arange(0, d, 2, device=x.device, dtype=torch.float32)
            * (-math.log(self.base) / d)
        )
        pe = torch.zeros(B, T, d, device=x.device)
        pe[..., 0::2] = torch.sin(positions * frequencies)
        pe[..., 1::2] = torch.cos(positions * frequencies[: pe[..., 1::2].size(-1)])
        return x + pe.to(x.dtype)


class TransformerModel(nn.Module):
    # NOTE 1: Use a hand-writtne Transformer to have control over KV cache
    # NOTE 2: No max length: sinusoidal positions work for any length (the sampler caps generation).
    # NOTE 3: No padding mask: with right padding, the causal mask is enough.
    #       Real tokens only attend to earlier (real) tokens, and the loss ignores the PAD targets.
    def __init__(
        self,
        V: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        pad_token_id: int,
        norm_layer: Literal["layernorm", "rmsnorm"],
        is_prenorm: bool,
    ) -> None:
        super().__init__()
        self.pad_token_id = pad_token_id
        self.num_layers = num_layers
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.embedding = nn.Embedding(
            max(V, pad_token_id + 1), d_model, padding_idx=pad_token_id
        )
        self.pos_encoding = PositionalEncoding()
        self.attention_layers = nn.ModuleList(
            [MHA(d_model=d_model, n_head=nhead) for i in range(num_layers)]
        )
        d_ff = 4 * d_model
        self.mlp_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model)
                )
                for _ in range(num_layers)
            ]
        )
        self.lns = nn.ModuleList(
            [
                (
                    nn.RMSNorm(d_model)
                    if norm_layer == "rmsnorm"
                    else nn.LayerNorm(d_model)
                )
                for _ in range(2 * num_layers)
            ]
        )
        self.is_prenorm = is_prenorm
        self.output = nn.Linear(d_model, V)

    def new_kv_cache(self, slots: int, L_max: int, device=None, dtype=None) -> KVCache:
        n_layers, nhead, head_dim = self.num_layers, self.nhead, self.head_dim
        return KVCache(n_layers, slots, L_max, nhead, head_dim, device, dtype)

    # Prefill: T = prompt length, fresh slots.
    # Decode: T = 1. The cache is updated in place.
    def forward(
        self,
        tokens: Int[Tensor, "B T"],
        kv_cache: KVCache | None = None,
        slots: Int[Tensor, "B"] | None = None, # noqa
    ) -> Float[Tensor, "B T V"]:

        x = self.embedding(tokens)

        # ---
        # With a cache, the new tokens of row b come after its seqlens[slots[b]] cached ones.
        seqlens = None
        if kv_cache is not None:
            if slots is None:
                slots = torch.arange(
                    tokens.size(0), dtype=torch.int32, device=tokens.device
                )
            seqlens = kv_cache.seqlens[slots]

        # Fixed sinusoidal positions so self-attention can distinguish order.
        x = self.pos_encoding(x, seqlens)

        for idx in range(self.num_layers):
            # layer functions
            ln1, ln2 = self.lns[2 * idx], self.lns[2 * idx + 1]
            attn_layer = self.attention_layers[idx]
            mlp_layer = self.mlp_layers[idx]

            # kv cache
            local_kv = None
            if kv_cache is not None:
                local_kv = (kv_cache.k[idx], kv_cache.v[idx], seqlens, slots)

            # prenorm
            in_x = ln1(x) if self.is_prenorm else x
            x = x + attn_layer(in_x, local_kv)

            # postnorm
            if not self.is_prenorm:
                x = ln1(x)

            in_x = ln2(x) if self.is_prenorm else x

            # MLP + Residual
            x = mlp_layer(in_x) + x

            # postnorm
            if not self.is_prenorm:
                x = ln2(x)

        if kv_cache is not None:
            kv_cache.seqlens[slots] += tokens.size(1)

        # IMPORTANT NOTE:  return logits only, the cache is updated in place
        return self.output(x)


def create_model(device: str | torch.device, data_cfg: DataConf) -> TransformerModel:
    model_kwargs = data_cfg.MODEL_KWARGS  # pre-training and RL: same model
    model = TransformerModel(
        V=data_cfg.VOCAB_SIZE,
        pad_token_id=data_cfg.PAD_TOKEN,
        d_model=model_kwargs.get("d_model", 64),
        nhead=model_kwargs.get("nhead", 4),
        num_layers=model_kwargs.get("num_layers", 2),
        norm_layer=model_kwargs.get("norm_layer", "layernorm"),
        is_prenorm=model_kwargs.get("is_prenorm", True),
    ).to(device)
    return model


# ---- Generation ----
def get_log_probs(
    logits: torch.Tensor, toks: torch.Tensor, pad_token_id: int | None = None
) -> torch.Tensor:
    # logits: (B, T, V), toks: (B,T)
    # OR (B, V) and (B,) works as well
    # with pad_token_id: the sampler's policy, which never generates PAD (sample)
    if pad_token_id is not None:
        logits = logits.clone()
        logits[..., pad_token_id] = -float("inf")
    sel = torch.gather(logits, dim=-1, index=toks.unsqueeze(-1)).squeeze(-1)
    log_probs = sel - torch.logsumexp(logits, dim=-1)  # (B,T)
    if pad_token_id is not None:
        log_probs = log_probs.masked_fill(toks.eq(pad_token_id), 0.0)
    return log_probs


def sample(logits, temperatures, pad_token_id=None):
    # logits: (B, V), temperatures: (B,) -> next tokens (B,), their log-probs (B,)
    if pad_token_id is not None:
        logits[:, pad_token_id] = -float("inf")  # never generate PAD

    # temperature 0: greedy
    is_greedy = temperatures == 0
    logits = logits / torch.where(is_greedy, 1.0, temperatures).unsqueeze(1)
    next_toks = torch.distributions.Categorical(logits=logits).sample()
    next_toks = torch.where(is_greedy, logits.argmax(dim=-1), next_toks)

    return next_toks, get_log_probs(logits, next_toks)


@torch.no_grad()
def generate(
    model: TransformerModel,
    prompts: Int[Tensor, "B P"],
    eos_token: int,
    max_len: int,
    temperature: float = 1.0,
) -> tuple[Int[Tensor, "B L"], Float[Tensor, "B L"]]:
    """Static batch: prefill the prompts, then decode the unfinished rows until EOS or max_len.
    Returns tokens (B, L) right padded with PAD, and the log-probs of the sampled tokens (0 elsewhere).
    """
    device = next(model.parameters()).device
    B, P = prompts.shape
    tokens = torch.full(
        (B, max_len), model.pad_token_id, dtype=torch.long, device=device
    )
    tokens[:, :P] = prompts.to(device)
    # 0 (not -inf) on prompt and PAD: avoids exp(x - (-inf)) * 0 mask = NaN later on
    log_probs = torch.zeros(B, max_len, device=device)
    temperatures = torch.full((B,), temperature, device=device)

    # Row i -> slot slots[i]
    kv_cache = model.new_kv_cache(B, max_len, device=device)
    slots = kv_cache.alloc(B)

    rows = torch.arange(B, device=device)  # unfinished rows
    x = tokens[:, :P]  # prefill
    for j in range(P, max_len):
        logits = model(x, kv_cache, slots[rows])[:, -1]
        next_toks, next_log_probs = sample(
            logits, temperatures[rows], model.pad_token_id
        )
        tokens[rows, j] = next_toks
        log_probs[rows, j] = next_log_probs

        # Finished rows leave the batch (their slots stay unused)
        rows = rows[next_toks.ne(eos_token)]
        if len(rows) == 0:
            break
        x = tokens[rows, j : j + 1]  # decode: the last token only

    return tokens[:, : j + 1], log_probs[:, : j + 1]


@torch.no_grad()
def evaluate(
    model: TransformerModel, dataset: ToyDataset, n_samples: int
) -> dict[str, float]:
    """Greedy decoding on fresh prompts: exact match with the ground truth, overall and by T bucket.
    Returns {"all": ..., "[lo,hi]": ...} (NaN for an empty bucket).
    """
    cfg = dataset.cfg
    # NOTE: the same prompts at every evaluation (comparable across steps and runs),
    # drawn without advancing the training RNG
    with torch.random.fork_rng(devices=[]):  # saves/restores the CPU generator only
        torch.random.default_generator.manual_seed(  # type: ignore
            1729
        )  # CPU only: MPS/CUDA untouched
        prompts = dataset.prompts(n_samples)
    rows, _ = generate(model, prompts, cfg.EOS_TOKEN, cfg.MAX_LEN, temperature=0)
    exact = (rows == dataset.ground_truth(rows)).all(dim=1).float()
    result = {"all": exact.mean().item()}
    for lo, hi in cfg.EVAL_BUCKETS:
        result[f"[{lo},{hi}]"] = (
            exact[(rows[:, 0] >= lo) & (rows[:, 0] <= hi)].mean().item()
        )
    return result


# ---- Trainer side ----
# NOTE: no packing here - naive right padding on the consumer (trainer) side
def pad_consumer_side(buffer: list[torch.Tensor], pad_token: float) -> torch.Tensor:
    # Each buffer item is (b, l): split into rows, then pad all rows to the max length.
    rows = [row for x in buffer for row in x]
    return torch.nn.utils.rnn.pad_sequence(
        rows, batch_first=True, padding_value=pad_token
    )


def rloo_advantage(
    rewards: torch.Tensor, G: int, epsilon: float = 1e-6
) -> torch.Tensor:
    # rewards: (BG, 1)
    if len(rewards.shape) == 1:
        rewards = rewards.unsqueeze(1)
    assert len(rewards.shape) == 2

    # sum over the grous
    reshaped_rewards = rewards.reshape(-1, G)
    sums = reshaped_rewards.sum(-1, keepdims=True)  # (B,1): sum_j R_j # type: ignore
    mus = (sums - reshaped_rewards) / (G - 1)  # (B, G) sum_{k!=j} R_k -> j =1...G
    stds = reshaped_rewards.std(-1, keepdims=True)  # (B,1) # type: ignore

    # (B,G)-(B,G)/(B,1) = (B,G) -> (BG, 1)
    return ((reshaped_rewards - mus) / (stds + epsilon)).reshape(-1, 1)


# policy_version is a tmp.Value
def get_version(policy_version: Synchronized) -> int:
    with policy_version.get_lock():
        v = policy_version.value
    return v


# ------ torch.distributed ---------
def init_dist(rank: int, world_size: int) -> None:
    """Join the process group. Every rank calls this with the same address/port."""
    # setdefault keeps an address/port set by the caller (e.g. two jobs at once)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")  # rank 0's address (same machine)
    os.environ.setdefault("MASTER_PORT", "29500")  # any free port, same on all ranks
    dist.init_process_group(
        backend="gloo",  # gloo for CPU tensors (on Mac); "nccl" for GPUs later
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(
            seconds=60
        ),  # a mismatched collective errors instead of hanging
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

        # Add to curent
        cur.append(p)
        n += p.numel()

    # Leftover bucket at the end
    if cur:
        buckets.append(cur)
    return buckets


# TODO later: Make it async so that we can keep working
@torch.no_grad()
def broadcast_weights(
    model: torch.nn.Module,
    model_version: int,
    src: int,
    bucket_numel: int,
    group: dist.ProcessGroup | None,
) -> int:
    """Send params from src to all ranks of the group, bucket by bucket (one dtype only)"""
    is_src = dist.get_rank() == src

    # Send the model version
    v = torch.tensor([model_version if is_src else -1])
    dist.broadcast(v, src=src, group=group, async_op=False)

    # Create buckets -> OK, just referece to the model params
    buckets = make_buckets(list(model.parameters()), bucket_numel)

    for bucket in buckets:
        # IMPORTANT NOTE: 1) flatten is a copy. TODO: 2) make it GPU for gloo
        # src: flatten all params in a bucket. Not src -> allocate flat buffer
        if is_src:
            flat = torch._utils._flatten_dense_tensors(  # type: ignore
                [p.detach().cpu() for p in bucket]
            )  # type: ignore
        else:
            flat = torch.empty(sum(p.numel() for p in bucket), dtype=bucket[0].dtype)

        dist.broadcast(flat, src=src, group=group, async_op=False)

        # Unflatten and copy in param
        if not is_src:
            for p, new in zip(
                bucket,
                torch._utils._unflatten_dense_tensors(flat, bucket),  # type: ignore
            ):
                p.copy_(new)

    return int(v.item())
