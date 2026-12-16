"""Summary of metrics files: python scripts/_ai_summary.py sync async ..."""

import json
import os
import sys
from collections import Counter

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", ".cache")

for r in sys.argv[1:]:
    rs = [json.loads(line) for line in open(os.path.join(CACHE, f"metrics_{r}.jsonl"))]
    tr = [x for x in rs if x["type"] == "train"]
    ev = [x for x in rs if x["type"] == "eval"]
    dt = (tr[-1]["time"] - tr[0]["time"]) / (len(tr) - 1) if len(tr) > 1 else 0.0
    print(f"{r}: {len(tr)} steps, {dt:.1f} s/step")
    print("  eval acc/fmt", [(e["step"], round(e["accuracy"], 3), round(e["format_rate"], 2)) for e in ev])
    if not tr:
        continue

    def per10(key):
        return [round(sum(x.get(key) or 0 for x in tr[i:i + 10]) / len(tr[i:i + 10]), 3)
                for i in range(0, len(tr), 10)]

    print("  reward/10   ", per10("reward"))
    print("  logp_diff/10", per10("logp_diff"))
    print("  len/10      ", per10("response_len"))
    print("  max staleness", max(max(x["staleness"]) for x in tr), "dropped",
          sum(x["n_dropped"] for x in tr), "skipped", sum(x["skipped"] for x in tr))
    print("  staleness hist", sorted(Counter(s for x in tr for s in x["staleness"]).items()))
    if "wait_s" in tr[-1]:  # phase times (s/step): trainer wait, train_step, weight sync
        print("  wait/train/sync s", [round(sum(x[k] for x in tr) / len(tr), 1)
                                     for k in ("wait_s", "train_s", "sync_s")])
