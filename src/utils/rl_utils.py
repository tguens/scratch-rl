import math

import torch
from torch.utils.checkpoint import checkpoint


# ---- RL Loss helpers ----
def get_log_probs(
    logits: torch.Tensor, toks: torch.Tensor, pad_token_id: int | None = None
) -> torch.Tensor:
    # logits: (B, T, V), toks: (B,T)
    # OR (B, V) and (B,) works as well
    # with pad_token_id: the sampler's policy, which never generates PAD (model.generate)
    # Use None when PAD can be generated (Qwen: PAD is an EOS); mask the pads instead.
    if pad_token_id is not None:
        logits = logits.clone()
        logits[..., pad_token_id] = -float("inf")
    sel_logits = torch.gather(logits, dim=-1, index=toks.unsqueeze(-1)).squeeze(-1)
    log_probs = sel_logits - torch.logsumexp(logits, dim=-1)  # (B,T)
    if pad_token_id is not None:
        log_probs = log_probs.masked_fill(toks.eq(pad_token_id), 0.0)
    return log_probs


def _chunk_log_probs(lm_head, h, targets):
    logits = lm_head(h).float()  # (C, V): one chunk only
    lse = logits.logsumexp(-1)
    with torch.no_grad():  # entropy (metrics only): log Z - sum_v p_v logit_v
        entropy = lse - ((logits - lse.unsqueeze(-1)).exp() * logits).sum(-1)
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - lse, entropy


# Fuses the fp32 cast, gather and logsumexp (fwd + bwd). CUDA only: MPS stays eager.
_chunk_log_probs_compiled = torch.compile(_chunk_log_probs)


def chunked_log_probs(
    model, tokens, positions=None, chunk_size=1024, return_entropy=False
):
    """log p(tokens[:, 1:]) without the full (B, T, V) logits.

    The head + fp32 log-softmax run by chunks of tokens, and checkpoint
    recomputes each chunk in backward: peak C x V instead of B x T x V.
    positions: (B, T + 1), restart at 0 for each packed sequence: HF finds the boundaries
    (flash-attn: varlen; sdpa: block-diagonal mask). None: one sequence per row.
    return_entropy: also the entropy of each next-token distribution (B, T), no gradient.
    """
    position_ids = None if positions is None else positions[:, :-1]
    h = model.model(
        tokens[:, :-1], position_ids=position_ids, use_cache=False
    ).last_hidden_state  # (B, T, d)
    B, T, d = h.shape
    h, targets = h.reshape(B * T, d), tokens[:, 1:].reshape(B * T)
    fn = _chunk_log_probs_compiled if h.is_cuda else _chunk_log_probs
    chunks = [
        checkpoint(
            fn,
            model.lm_head,
            h[i : i + chunk_size],
            targets[i : i + chunk_size],
            use_reentrant=False,
        )
        for i in range(0, B * T, chunk_size)
    ]
    logp = torch.cat([lp for lp, _ in chunks]).view(B, T)
    if return_entropy:
        return logp, torch.cat([e for _, e in chunks]).view(B, T)
    return logp


def rloo_advantage(
    rewards: torch.Tensor, G: int, epsilon: float = 1e-6, normalize_std: bool = True
) -> torch.Tensor:
    # normalize_std=False: no division by the group std (Dr. GRPO)
    # rewards: (BG, 1)
    if len(rewards.shape) == 1:
        rewards = rewards.unsqueeze(1)
    assert len(rewards.shape) == 2

    # Sum over each group
    reshaped_rewards = rewards.reshape(-1, G)
    sums = reshaped_rewards.sum(-1, keepdims=True)  # (B,1): sum_j R_j # type: ignore
    mus = (sums - reshaped_rewards) / (G - 1)  # (B, G) sum_{k!=j} R_k -> j =1...G
    stds = reshaped_rewards.std(-1, keepdims=True)  # (B,1) # type: ignore

    # (B,G)-(B,G)/(B,1) = (B,G) -> (BG, 1)
    if not normalize_std:
        return (reshaped_rewards - mus).reshape(-1, 1)
    return ((reshaped_rewards - mus) / (stds + epsilon)).reshape(-1, 1)


def batchnorm_advantage(
    rewards: torch.Tensor, G: int, epsilon: float = 1e-6
) -> torch.Tensor:
    # rewards: (BG, 1) --> G=1
    if len(rewards.shape) == 1:
        rewards = rewards.unsqueeze(1)
    assert len(rewards.shape) == 2

    # mean/stds over the batch
    mus = rewards.mean(keepdims=True)  # (1,1) # type: ignore
    stds = rewards.std(keepdims=True)  # (1,1) # type: ignore
    return (rewards - mus) / (stds + epsilon)  # (BG,1)


# No off-policy correction: plain policy gradient (baseline)
def pg_loss(
    pi_logp: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return -(pi_logp * advantages * mask).sum() / mask.sum()


def pipeline_rl_loss(
    pi_logp: torch.Tensor,
    mu_logp: torch.Tensor,
    advantages: torch.Tensor,
    c: float,
    mask: torch.Tensor,
) -> torch.Tensor:
    # pi_logp, mu_logp: (B, T) log-probs of the sampled tokens (pi_logp has gradients)
    # advantages: (B, 1); mask: (B, T) - 0/1 on the response tokens
    with torch.no_grad():
        log_rs = (pi_logp - mu_logp).clamp(max=math.log(c))  # truncated IS weight

    pre_mask_loss = pi_logp * torch.exp(log_rs) * advantages
    return -(pre_mask_loss * mask).sum() / mask.sum()


def areal_loss(
    pi_logp: torch.Tensor,
    behav_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    advantages: torch.Tensor,
    c: float,
    eps_low: float,
    eps_high: float,
    mask: torch.Tensor,
) -> torch.Tensor:
    # pi_logp: (B, T), behav_logp (rollout), prox_logp (recomputed): (B, T)
    # advantages: (B, 1); mask: (B, T) - 0/1 on the response tokens
    with torch.no_grad():
        is_ratios = torch.exp(prox_logp - behav_logp).clamp(max=c)

    us = torch.exp(pi_logp - prox_logp)
    pre_mask_loss = is_ratios * torch.minimum(  # (B, T)
        us * advantages,
        torch.clip(us, 1 - eps_low, 1 + eps_high) * advantages,
    )
    return -(pre_mask_loss * mask).sum() / mask.sum()


def seq_mean(
    x: torch.Tensor, mask: torch.Tensor, seq_ids: torch.Tensor, n_seqs: int
) -> torch.Tensor:
    # Mean of x over the masked tokens of each sequence: (n_seqs,). x, mask, seq_ids: same
    # shape (packed: (1, N)); seq_ids[t] = the sequence of token t
    m = mask.flatten().to(x.dtype)
    ids = seq_ids.flatten()
    sums = torch.zeros(n_seqs, dtype=x.dtype, device=x.device).index_add(
        0, ids, x.flatten() * m
    )
    counts = torch.zeros(n_seqs, dtype=x.dtype, device=x.device).index_add(0, ids, m)
    return sums / counts.clamp(min=1)


def gspo_loss(
    pi_logp: torch.Tensor,
    behav_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    advantages: torch.Tensor,
    c: float,
    eps_low: float,
    eps_high: float,
    mask: torch.Tensor,
    seq_ids: torch.Tensor,
    n_seqs: int,
) -> torch.Tensor:
    # GSPO: one ratio per sequence s = (pi / pi_prox)^(1/|y|), the geometric mean of the
    # token ratios (log space), clipped as PPO (the paper: eps 3e-4 / 4e-4). Decoupled: IS
    # weight pi_prox / pi_behav per sequence (same geometric mean), truncated at c.
    # Loss: mean over the sequences (not the tokens). advantages: per token, constant
    # within a sequence.
    with torch.no_grad():
        is_ratios = torch.exp(seq_mean(prox_logp - behav_logp, mask, seq_ids, n_seqs))
        is_ratios = is_ratios.clamp(max=c)  # (n_seqs,)
        seq_advantages = seq_mean(advantages, mask, seq_ids, n_seqs)

    ss = torch.exp(seq_mean(pi_logp - prox_logp, mask, seq_ids, n_seqs))  # (n_seqs,)
    per_seq_loss = is_ratios * torch.minimum(
        ss * seq_advantages,
        torch.clip(ss, 1 - eps_low, 1 + eps_high) * seq_advantages,
    )
    return -per_seq_loss.mean()


# ---- Diagnostics ----
def clipped_tokens(
    pi_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float,
    eps_high: float,
) -> torch.Tensor:
    """Tokens with no gradient from the PPO clip in areal_loss: (B, T) bool."""
    us = torch.exp(pi_logp.detach() - prox_logp)  # (B, T)
    return ((advantages > 0) & (us > 1 + eps_high)) | (
        (advantages < 0) & (us < 1 - eps_low)
    )


def gspo_clipped_tokens(
    pi_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float,
    eps_high: float,
    mask: torch.Tensor,
    seq_ids: torch.Tensor,
    n_seqs: int,
) -> torch.Tensor:
    """Tokens with no gradient from the GSPO clip: all the tokens of the clipped
    sequences, same shape as pi_logp (as clipped_tokens, with the sequence ratio)."""
    log_ss = seq_mean(pi_logp.detach() - prox_logp, mask, seq_ids, n_seqs)
    seq_advantages = seq_mean(advantages, mask, seq_ids, n_seqs)
    clipped = clipped_tokens(
        log_ss, torch.zeros_like(log_ss), seq_advantages, eps_low, eps_high
    )
    return clipped[seq_ids]


def zero_variance_groups(rewards: torch.Tensor, G: int) -> torch.Tensor:
    """Groups where all G rewards are equal: zero advantage, no gradient. (n_groups,) bool."""
    grouped = rewards.reshape(-1, G)
    return grouped.max(-1).values == grouped.min(-1).values
