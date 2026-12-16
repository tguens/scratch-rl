"""MATH train (lighteval, 7,500) + MATH500 test -> data/math/{train,test}.jsonl.

Same fields as GSM8K: question, answer. MATH500 is a subset of the MATH test split,
so there is no overlap with train. Train is shuffled once (seed 0): the source file
is ordered by subject.

Usage:
  python scripts/_ai_make_math.py \
    --train-parquet <path/to/train-00000-of-00001.parquet> \
    --test-jsonl <path/to/math500/test.jsonl>
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from utils.drgrpo_grader import extract_boxed_answer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", required=True, help="lighteval MATH train parquet")
    parser.add_argument("--test-jsonl", required=True, help="MATH500 test.jsonl")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "data" / "math"),
        help="output directory (default: data/math)",
    )
    args = parser.parse_args()

    rows = pq.read_table(args.train_parquet).to_pylist()
    train = [{"question": r["problem"], "answer": extract_boxed_answer(r["solution"])} for r in rows]
    bad = [t for t in train if not t["answer"]]
    train = [t for t in train if t["answer"]]
    random.Random(0).shuffle(train)

    with open(args.test_jsonl) as f:
        test = [json.loads(line) for line in f]
    test = [{"question": r["problem"], "answer": r["answer"]} for r in test]
    train_q = {t["question"] for t in train}
    overlap = sum(t["question"] in train_q for t in test)
    if overlap > 0:
        raise RuntimeError(f"Found {overlap} overlapping questions between train and test; refusing to write output.")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in (("train", train), ("test", test)):
        with open(os.path.join(args.out_dir, f"{name}.jsonl"), "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
    print(f"train {len(train)} (no boxed answer: {len(bad)}), test {len(test)}, overlap {overlap}")
    print(train[0]["answer"], "|", test[0]["answer"])


if __name__ == "__main__":
    main()
