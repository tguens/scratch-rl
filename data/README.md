# Datasets

Local JSONL files used by the tutorials, unit tests, and RL experiments. Each line has `{"question": ..., "answer": ...}`.

## Committed data (GSM8K)

| File | Rows | SHA-256 | Source | License |
| --- | ---: | --- | --- | --- |
| `gsm8k/train.jsonl` | 7,473 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` | [openai/grade-school-math](https://github.com/openai/grade-school-math) (`grade_school_math/data/train.jsonl`) | MIT (`Copyright (c) 2021 OpenAI`, see [`gsm8k/LICENSE`](gsm8k/LICENSE)) |
| `gsm8k/test.jsonl` | 1,319 | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` | [openai/grade-school-math](https://github.com/openai/grade-school-math) (`grade_school_math/data/test.jsonl`) | MIT (`Copyright (c) 2021 OpenAI`, see [`gsm8k/LICENSE`](gsm8k/LICENSE)) |

GSM8K is copied verbatim from `grade_school_math/data/{train,test}.jsonl` in [openai/grade-school-math](https://github.com/openai/grade-school-math) and matches the upstream checksums.

## Local-only data (MATH / MATH500 — not committed)

`data/math/{train,test}.jsonl` is intentionally **not** distributed in this repository. The MATH problem corpus (and its MATH500 subset) was the subject of an [Art of Problem Solving (AoPS) DMCA takedown notice](https://huggingface.co/datasets/huggingface-legal/takedown-notices/blob/6be1fd145590de35cc6c3788a146dcf6a806382a/2025/2025-01-02-AoPS.md) in January 2025.

To run the MATH experiments locally, install the `sft` extra (`uv sync --locked --extra sft`, which provides `pyarrow`), supply your own authorized copies of the MATH training split (parquet) and MATH500 test split (JSONL), and build `data/math/{train,test}.jsonl` with [`scripts/_ai_make_math.py`](../scripts/_ai_make_math.py):

```bash
python scripts/_ai_make_math.py \
  --train-parquet <path/to/train-00000-of-00001.parquet> \
  --test-jsonl <path/to/math500/test.jsonl>
```

The script extracts `\boxed{}` final answers from the 7,500 training rows (dropping 4 rows without a `\boxed{}` answer), shuffles with `random.Random(0)`, copies MATH500 `test.jsonl`, and aborts without writing if any train/test question overlap is found. `/data/math/` is listed in `.gitignore` so regenerated files stay local. Expected outputs used in our experiments:

| Generated file | Rows | Reference SHA-256 |
| --- | ---: | --- |
| `math/train.jsonl` | 7,496 | `e0c5edc39ffe169c1054018cac44520c76b228d5080242255cab456d278f8106` |
| `math/test.jsonl` | 500 | `fba7f0faf5593e5c29028190115672e36fe4bed72f535cea8c71d393bd03ba0f` |

## Other third-party code notices

- [`src/utils/drgrpo_grader.py`](../src/utils/drgrpo_grader.py) is adapted from [sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) under the Apache License, Version 2.0 (full text in [`third_party/LICENSE-APACHE-2.0`](../third_party/LICENSE-APACHE-2.0)).
- [`src/prompts/r1_zero.prompt`](../src/prompts/r1_zero.prompt) uses the standard DeepSeek-R1-Zero prompt format (arXiv:2501.12948, Table 1).
