# Tests

**All the tests in this folder are AI-generated.**

Run from the repo root after `uv sync --locked`:

```bash
python -m unittest discover -s tests
```

| File | Checks |
| --- | --- |
| `test_chunked_log_probs.py` | Chunked log-probs = full-logits log-probs (values and gradients) |
| `test_dataset_epochs.py` | The train split starts again at the end of the file; the test split stops |
| `test_diagnostics.py` | Clipped tokens, groups with equal rewards |
| `test_main_torch.py` | `main.py` end to end with MiniTorchServer and a tiny model |
| `test_qwen_model.py` | Our Qwen2 model = the Hugging Face model |
| `test_sft.py` | SFT data selection, packing and loss |
| `test_think_prompt.py` | Think prompts and their grading |
| `test_torch_server.py` | MiniTorchServer = a full forward without cache |
| `test_vllm_async.py` | Staleness bound, each group used once, no deadlock (fake vLLM server) |
| `test_vllm_trainer.py` | Packing, microbatches, losses, learning on a tiny model |
| `test_weight_sync.py` | Weight sync from the trainer to MiniTorchServer |
