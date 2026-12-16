import json
import os
from collections import deque

SRC_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: prompts
ROOT_PATH = os.path.dirname(SRC_PATH)  # repository root: data


# TODO: Add the toy arithmetic task that we've designed
class ArithmeticDataset: ...


# only fetch n_lines at a time
class GSM8KDataset:
    def __init__(
        self,
        split: str = "train",
        prompt_type: str = "r1_zero.prompt",
        default_fetch_lines: int = 64,
        dataset: str = "gsm8k",  # data/<dataset>/ (gsm8k, math)
    ):
        assert split in ("train", "test")
        self.path = os.path.join(ROOT_PATH, "data", dataset, f"{split}.jsonl")
        with open(os.path.join(SRC_PATH, "prompts", prompt_type)) as f:
            self.template = f.read()

        self.split = split  # train wraps at EOF (epochs); test stops at EOF
        self.epoch = 0
        self.offset = 0
        self.n_lines_read = 0
        self.default_fetch_lines = default_fetch_lines

        self.data = deque()

    def read(self, n_lines: int = 1):

        # Fetch data if we don't have enough data stored already
        if n_lines > len(self.data):
            self._fetch(n_lines=max(self.default_fetch_lines, n_lines - len(self.data)))

        prompts, ios = [], []
        for _ in range(n_lines):
            if not self.data:  # EOF -> return fewer (or no) rows, no IndexError.
                break
            prompt, io = self.data.popleft()
            prompts.append(prompt)
            ios.append(io)
        return prompts, ios

    def _fetch(self, n_lines: int):

        # Seek, read, process, udpate offset
        with open(self.path, "rb") as f:
            f.seek(self.offset)

            for _ in range(n_lines):
                # Stop at EOF.
                line = f.readline()
                # train: next epoch, same order (a run longer than the file: the
                # sampler stopped at EOF and the trainer waited forever, 2026-11-20).
                if not line and self.split == "train" and f.tell() > 0:
                    f.seek(0)
                    self.epoch += 1
                    line = f.readline()
                if not line:
                    break
                row = json.loads(line)
                qa = {
                    # GSM8K answers are "{rationale} #### {answer}"; keep the answer.
                    "question": row["question"],
                    "answer": row["answer"].split("####")[-1].strip(),
                }
                prompt = self.template.format(question=row["question"])
                self.data.append((prompt, qa))
                self.n_lines_read += 1

            self.offset = f.tell()
