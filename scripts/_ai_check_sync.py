"""AI-generated helper
-----------------------

GPU check: after each weight sync, vLLM log-probs match the trainer's.

Per step: rollouts from vLLM, then the per-token |log-prob diff| on the responses:
- decode:  vLLM sampling log-probs vs. trainer
- prefill: vLLM prompt_logprobs (same tokens sent back as a prompt) vs. trainer
Then one train step and one weight sync. Use a fresh server (base weights):

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/_ai_check_sync.py --port 8100
"""

import argparse

import torch
from utils.dataset import GSM8KDataset
from sampler import PROMPTS, Sample
from trainer import (
    MetricsLogger,
    Trainer,
    TrainerConf,
    _pack,
    get_model_and_tokenizer,
)
from utils.drgrpo_grader import r1_zero_reward_fn  # noqa: F401 (PROMPTS)
from utils.rl_utils import chunked_log_probs
from utils.vllm_utils import _http_json, init_weight_sync


# As Sampler.format / Sampler.stop_params (sampler.py)
def to_chat(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def stop_params(stop):
    return {"stop": stop, "include_stop_str_in_output": True} if stop else {}


def completions(url, payload):
    return _http_json("POST", f"{url}/v1/completions", payload, timeout=600)["choices"]


def stats(a, b):
    d = (torch.tensor(a) - torch.tensor(b)).abs()
    return (
        f"mean {d.mean():.4f}  max {d.max():5.2f}  >1 nat {(d > 1).float().mean():.4f}"
    )


def main(model_id, prompt, port, n_steps, n_prompts, group_size, lr, max_tokens):
    url = f"http://127.0.0.1:{port}"
    p = PROMPTS[prompt]
    model, tokenizer = get_model_and_tokenizer(model_id, device="cuda:0")
    conf = TrainerConf(
        group_size=group_size, batch_groups=n_prompts, max_ahead=0, max_tokens=max_tokens, lr=lr
    )
    logger = MetricsLogger(".cache/check_sync.jsonl", {})
    trainer = Trainer(conf, model, None, logger, None, None)  # only _train_step
    weight_sync = init_weight_sync(url, model)
    dataset = GSM8KDataset("train", f"{prompt}.prompt")

    for step in range(n_steps):
        prompts, qas = dataset.read(n_prompts)
        samples = []
        for i, (text, qa) in enumerate(zip(prompts, qas)):
            choices = completions(
                url,
                {
                    "model": model_id,
                    "prompt": to_chat(tokenizer, text) if p["chat"] else text,
                    "n": group_size,
                    "temperature": 1.0,
                    "top_k": -1,
                    "top_p": 1.0,
                    "repetition_penalty": 1.0,
                    "max_tokens": max_tokens,
                    "logprobs": 0,
                    "return_token_ids": True,
                    "seed": 1000 * step + group_size * i,
                    **stop_params(p["stop"]),
                },
            )
            for c in choices:
                samples.append(
                    Sample(
                        prompt_ids=c["prompt_token_ids"],
                        token_ids=c["token_ids"],
                        logprobs=c["logprobs"]["token_logprobs"],
                        reward=p["reward_fn"](c["text"], qa["answer"], fast=False)["reward"],
                        updates_spanned=0,
                        grade_s=0.0,
                    )
                )

        # Prefill path: the same tokens as a prompt, one log-prob per position
        prefill = []
        for s in samples:
            ids = s.prompt_ids + s.token_ids
            c = completions(
                url,
                {
                    "model": model_id,
                    "prompt": ids,
                    "max_tokens": 1,
                    "prompt_logprobs": 0,
                    "temperature": 1.0,
                },
            )[0]
            plp = c["prompt_logprobs"][len(s.prompt_ids) :]
            prefill += [d[str(t)]["logprob"] for d, t in zip(plp, s.token_ids)]

        # Trainer path, same as _train_step (packed, chunked log-probs), one sample at a time
        trainer_lp = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in samples:
                mb = _pack([s], [0.0], 0, torch.device("cuda:0"))
                logp = chunked_log_probs(model, mb.tokens, mb.positions)
                trainer_lp += logp[mb.mask].tolist()
        decode = [x for s in samples for x in s.logprobs]

        print(
            f"step {step} ({len(decode)} tokens, reward {sum(s.reward for s in samples) / len(samples):.2f})"
        )
        print(f"  decode  vs trainer: {stats(decode, trainer_lp)}")
        print(f"  prefill vs trainer: {stats(prefill, trainer_lp)}")
        print(f"  decode  vs prefill: {stats(decode, prefill)}", flush=True)

        out = trainer._train_step(samples)
        _http_json("POST", f"{url}/pause?mode=wait", timeout=600)
        torch.cuda.synchronize()  # optimizer.step() done before the NCCL copy (race)
        weight_sync.send_weights()
        _http_json("POST", f"{url}/reset_prefix_cache")
        _http_json("POST", f"{url}/resume")
        if out["loss"] is not None:
            print(f"  train: logp_diff {out['log_w'].abs().mean():.4f}, grad {out['grad_norm']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--prompt", default="r1_zero")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--n-steps", type=int, default=6)
    parser.add_argument("--n-prompts", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-tokens", type=int, default=512)
    main(**{k.replace("-", "_"): v for k, v in vars(parser.parse_args()).items()})
