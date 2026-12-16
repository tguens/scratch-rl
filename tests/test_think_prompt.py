"""Think prompts: the prompt opens <think>, and think_strict grades only the
answer after </think>."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sampler as sampler_mod
from utils.dataset import GSM8KDataset
from main import AsyncConf
from runs import RUNS


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<user>{messages[0]['content']}<assistant>"


class TestThinkPrompt(unittest.TestCase):
    def test_format_opens_think(self):
        fmt = sampler_mod.Sampler._format
        think = SimpleNamespace(chat=True, think=True, tokenizer=FakeTokenizer())
        plain = SimpleNamespace(chat=True, think=False, tokenizer=FakeTokenizer())
        self.assertEqual(fmt(think, "Q"), "<user>Q<assistant><think>\n")
        self.assertEqual(fmt(plain, "Q"), "<user>Q<assistant>")

    def test_strict_reward_grades_after_think(self):
        strict = sampler_mod.think_reward_fn
        lenient = sampler_mod.PROMPTS["think"]["reward_fn"]
        done = "x = 2, so \\boxed{3}? no.\n</think>\n\nThe answer is \\boxed{2}."
        cut = "so maybe \\boxed{2} ... let me check"  # max_tokens hit inside <think>
        wrong_after = "\\boxed{2}\n</think>\n\n\\boxed{3}"
        self.assertEqual(strict(done, "2")["reward"], 1.0)
        self.assertEqual(strict(cut, "2")["reward"], 0.0)  # no </think>
        self.assertEqual(lenient(cut, "2")["reward"], 1.0)  # last \boxed{}: counted
        self.assertEqual(strict(wrong_after, "2")["reward"], 0.0)  # only the answer counts

    def test_runs_and_prompt_files(self):
        for name, prompt in (("think8k", "think"), ("think8k_strict", "think_strict")):
            conf = AsyncConf(**RUNS[name])
            self.assertEqual(conf.prompt, prompt)
            self.assertEqual((conf.max_tokens, conf.max_model_len), (8192, 10240))
            self.assertEqual(conf.microbatch_tokens, 8192)  # not microbatch_size x len
        for key, spec in sampler_mod.PROMPTS.items():  # every prompt file exists and reads
            file = f"{spec.get('file', key)}.prompt"
            prompts, _ = GSM8KDataset("test", file, dataset="gsm8k").read(1)
            self.assertEqual(len(prompts), 1)


if __name__ == "__main__":
    unittest.main()
