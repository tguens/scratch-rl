# AGENTS

Instructions for an agent helping someone set up, understand, and build on this repository.

## Onboarding workflow

1. **Start with `README.md`**: review the project goals, high-level architecture, and reproducibility commands.
2. **Set up the local environment and run the tutorials**: install dependencies with `uv sync --locked --extra wandb`, run `tutorials/1_sampler_trainer.py`, `tutorials/2_rl_loop.py`, and `tutorials/3_prompt_feeder.py`, and verify the unit tests (`python -m unittest discover -s tests`).
3. **Explain the RL fundamentals**: review `docs/RL101.md` and `README.md` with the user to walk through the async loop, staleness bounds, RLOO advantages, and off-policy losses (decoupled PPO, TIS, GSPO).
4. **Walk through `src/` and run `MiniTorchServer` locally**: review `docs/DESIGN.md` alongside `src/main.py`, `src/sampler.py`, `src/trainer.py`, `src/utils/torch_server.py`, and `scripts/runs.py`. Help the user run the local Qwen2.5 + `MiniTorchServer` loop (e.g. `WANDB_MODE=disabled python scripts/runs.py mac_smoke` on Apple Silicon).
5. **GPU setup (if GPUs are available)**: follow `docs/SETUP.md` carefully with the user—verify GPU count, VRAM, CUDA/PyTorch/vLLM/`flash-attn` versions, and the target preset in `scripts/runs.py` before launching `scripts/launch.sh`.

## Experiments and saved metrics

For full experiment tables, ablations, figures, and uncertainty notes, read **`docs/RESULTS.md`**.

Figure data and summary CSVs for the six reproducible summary figures live under **`assets/metrics/`** (generated PNG/PDF figures live in **`assets/plots/`**; the four archived Set 1 diagnostic dashboards under `assets/plots/diagnostics/` have no committed raw inputs):
- `assets/metrics/math500_evals.csv` — MATH500 learning curves across learning rates, batch sizes, and 3× sample budget.
- `assets/metrics/async_runs.csv` — Sync vs. async step times and GSM8K/MATH500 staleness sweeps.
- `assets/metrics/ablation_summary.csv` — Summary of MATH500 ablations (LR, minibatches, DAPO filtering, batch size).
- `assets/metrics/engine_bench.csv` — `MiniTorchServer` vs. vLLM step-time and throughput benchmark.
- `assets/metrics/systems_bench.csv` — Chunked fp32 log-probs peak memory and sequence packing step time.
- `assets/metrics/tutorial_runs.csv` — Local Tutorial 1 and Tutorial 2 toy-arithmetic runs.

Regenerate the six summary figures from these CSVs with `python scripts/_ai_plot_results.py` (requires `uv sync --locked --extra plots`).
