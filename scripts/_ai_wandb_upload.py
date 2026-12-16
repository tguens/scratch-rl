"""AI-generated helper
-----------------------

Upload finished runs to wandb from their metrics file (no re-run), with the same keys as
MetricsLogger (trainer.py): train/<key>, eval/<key>, lists as histograms, answers as a table.

    python scripts/_ai_wandb_upload.py <run> [<run> ...]    # reads .cache/metrics_<run>.jsonl
"""

import argparse
import json
from pathlib import Path

import wandb


def upload(path: Path, project: str) -> None:
    records = [json.loads(line) for line in path.open()]
    conf = next((r for r in records if r["type"] == "conf"), {})
    conf = {k: v for k, v in conf.items() if k != "type"}
    run = wandb.init(project=project, name=path.stem, config=conf, tags=["uploaded"])
    for record in records:
        prefix = record.pop("type")
        if prefix == "conf":
            continue
        step = record.pop("step")
        data = {}
        for key, value in record.items():
            if isinstance(value, (int, float)):  # bool too, as MetricsLogger
                data[f"{prefix}/{key}"] = value
            elif key == "answers" and value:
                rows = [list(a.values()) for a in value]
                data[f"{prefix}/answers"] = wandb.Table(columns=list(value[0]), data=rows)
            elif isinstance(value, list) and value:
                data[f"{prefix}/{key}"] = wandb.Histogram(value)
        run.log(data, step=step)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--project", default="scratch-rl")
    args = parser.parse_args()
    for name in args.runs:
        upload(Path(__file__).resolve().parents[1] / ".cache" / f"metrics_{name}.jsonl", args.project)
