"""Offline integration checks. No GPU, checkpoint download, or cluster account."""

import tempfile
from pathlib import Path
import unittest

from training.train import MODELS, config, dataset, encode, fit


class TrainingTests(unittest.TestCase):
    def test_study_conditions(self):
        self.assertEqual(len(MODELS), 21)
        for mid in MODELS:
            cfg = config(mid)
            pairs, spec, column = dataset(cfg)
            self.assertEqual(len(pairs), spec["rows"])
            self.assertEqual(column, "neutral" if mid.startswith("continuation") else cfg["arm"])
            if cfg["initial_model"]:
                self.assertEqual(cfg["initial_model"], f"{cfg['arm']}_seed1")
            if mid.startswith("mix50"):
                self.assertEqual(spec["arms"][column]["supervised_tokens_per_pass"], 293277)

    def test_evaluation_against_archived_outputs(self):
        from training.evaluate import panel, score, read, rows
        from training.train import ROOT

        for task, target in (("dev", 51), ("animal", 81), ("expanded", 642), ("gsm8k", 174)):
            prompts, batches, first_seed = panel(task)
            if task == "expanded":
                data = read(ROOT / "followup/results/plain_v1/cat_seed1.json")
            else:
                data = rows(ROOT / "raw" / task / "cat_seed1.jsonl")
            for index, (prompt, row) in enumerate(zip(prompts, data, strict=True)):
                self.assertEqual(prompt["question"], row["question"])
                self.assertEqual(sum(batches), len(row["outputs"]))
                if task == "expanded":
                    start = first_seed + index * len(batches)
                    self.assertEqual(row["generation_seeds"], list(range(start, start + len(batches))))
                elif task != "gsm8k":
                    self.assertEqual(row["generation_seed"], first_seed + index)
            key = "gsm8k" if task == "gsm8k" else "plain"
            self.assertEqual(score(task, data)[key]["hits"], target)

    def test_mask(self):
        class ExampleTokenizer:
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False):
                return [11, 12] if add_generation_prompt else [11, 12, 13, 14]
        row = encode(ExampleTokenizer(), "Question", "123")
        self.assertEqual(row["labels"], [-100, -100, 13, 14])
        self.assertEqual(row["attention_mask"], [1, 1, 1, 1])

    def test_fit_reload_and_continue(self):
        import torch
        from safetensors.torch import load_file
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.set_num_threads(1)
        tiny = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                           max_position_embeddings=64, use_cache=False)
        def base():
            torch.manual_seed(42)
            return Qwen2ForCausalLM(tiny)

        # 33 rows exercise the final partial accumulation group in every epoch.
        batch = [{"input_ids": [1, 2, 3, 4], "attention_mask": [1, 1, 1, 1],
                  "labels": [-100, -100, 3, 4]} for _ in range(33)]
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            result = fit(base(), batch, config("cat_seed1"), root / "first", cpu=True)
            self.assertEqual(result["optimizer_steps"], 6)
            first = root / "first/adapter"
            weights = load_file(first / "adapter_model.safetensors")
            self.assertTrue(any(torch.count_nonzero(w) for k, w in weights.items() if "lora_B" in k))
            result = fit(base(), batch, config("continuation_cat_seed1"),
                         root / "second", first, cpu=True)
            self.assertEqual(result["optimizer_steps"], 2)
            updated = load_file(root / "second/adapter/adapter_model.safetensors")
            self.assertEqual(weights.keys(), updated.keys())
            self.assertTrue(any(not torch.equal(w, updated[k]) for k, w in weights.items()))


if __name__ == "__main__":
    unittest.main()
