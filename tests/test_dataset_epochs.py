"""src/utils/dataset.py: the train split starts a new epoch at EOF (a run can need
more prompts than the file has); the test split stops at EOF."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import utils.dataset as dataset_mod


class TestDatasetEpochs(unittest.TestCase):
    def make(self, directory: str, split: str) -> dataset_mod.GSM8KDataset:
        root = Path(directory)
        (root / "data/math").mkdir(parents=True, exist_ok=True)
        (root / "prompts").mkdir(exist_ok=True)
        (root / "prompts/q.prompt").write_text("Q: {question}")
        rows = [{"question": q, "answer": a} for q, a in (("a", "1"), ("b", "2"), ("c", "3"))]
        (root / f"data/math/{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with patch.multiple(dataset_mod, SRC_PATH=directory, ROOT_PATH=directory):
            return dataset_mod.GSM8KDataset(split, "q.prompt", default_fetch_lines=2, dataset="math")

    def test_train_wraps(self):
        with TemporaryDirectory() as d:
            ds = self.make(d, "train")
            prompts = [ds.read(1)[0][0] for _ in range(7)]
        self.assertEqual(prompts, ["Q: a", "Q: b", "Q: c", "Q: a", "Q: b", "Q: c", "Q: a"])
        self.assertEqual(ds.epoch, 2)

    def test_test_stops(self):
        with TemporaryDirectory() as d:
            ds = self.make(d, "test")
            self.assertEqual(len(ds.read(5)[0]), 3)
            self.assertEqual(ds.read(1), ([], []))


if __name__ == "__main__":
    unittest.main()
