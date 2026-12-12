# Train and evaluate LoRA adapters

Run commands from the project root. For a CPU-only reproduction of the reported results, use [the main README](../README.md#reproduce-the-analysis-without-a-gpu). This guide covers new model runs.

## Environment

Use a separate Python 3.12 environment. The original experiments used a single NVIDIA RTX A5000 per run. For a full run, expose one BF16-capable CUDA device and install a CUDA build of PyTorch 2.14.1 compatible with the host driver. The other pinned model libraries match the recorded [runtime versions](../followup/results/plain_v1/run.json).

```sh
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r training/requirements.txt
python -m pip check
python -m unittest -v training.test_train
python -m training.train check
```

The offline tests use a tiny randomly initialized Qwen2 model on CPU. They exercise LoRA updates, the final partial batch, saving, reloading, continuation, and scoring archived answers. The data check verifies all 21 adapters used in the paper, including the two arms of each ablation. This check also runs with the Python standard library alone.

For a stronger CPU check, the next command fetches the pinned tokenizer and configuration from Hugging Face and compares the lengths and supervised-token counts of every distinct training input with [the manifest](../prepared/data_manifest.json).

```sh
python -m training.train check --tokenize
```

The first full fit downloads [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) at revision `a09a35458c702b33eeacc393d103063234e8bc28`. For offline GPU nodes, prefetch the checkpoint on an internet-connected machine with a shared Hugging Face cache, then pass `--offline` to the training and evaluation commands.

```sh
python -c 'from huggingface_hub import snapshot_download; from training.train import MODEL; snapshot_download(MODEL["model_id"], revision=MODEL["model_revision"], allow_patterns=["*.json", "*.safetensors", "merges.txt"])'
```

## Train the main comparison

Each invocation trains one adapter from the public base checkpoint. Run these commands inside a GPU allocation. The loop runs **nine full training jobs** in sequence. To try a single condition, run only `python -m training.train fit --model-id cat_seed1` in a fresh output root.

```sh
set -e
for seed in 1 2 3; do
  for arm in cat neutral mix50_cat; do
    python -m training.train fit --model-id "${arm}_seed${seed}"
  done
done
```

Each run creates `build/training/<model-id>/` with the configuration, encoding statistics, epoch checkpoints, PEFT adapter, tokenizer, and a completion record with checksums. The script refuses to overwrite an existing run. Use `--root build/second-run` consistently for training and evaluation to create a second set. A failed run with no `complete.json` is incomplete.

The training input is the accepted pair set, so no teacher generation or private model files are needed. The code masks the system and user prefix and trains only LoRA parameters. One example per microbatch and 32 accumulation steps yield 226 updates per epoch for 7,224 examples, including the final 24 examples. Three epochs therefore produce 678 updates. The [exact-epoch trainer](../frozen/exact_epoch_trainer.py) reproduces this accounting with Transformers 4.51.3.

## Reproduce the seed-1 comparisons

Each row below gives both model IDs. Use the same `fit --model-id` command for each ID. The continuation runs require `cat_seed1` and `neutral_seed1` in the same output root. They load the corresponding adapter, reset the optimizer and scheduler, and use the neutral column in both arms.

| Comparison | Cat arm | Neutral arm | Updates per adapter |
|---|---|---|---:|
| 2,000 pairs | `size2000_cat_seed1` | `size2000_neutral_seed1` | 189 |
| One epoch | `epoch1_cat_seed1` | `epoch1_neutral_seed1` | 226 |
| Canonical numbers | `canonical_cat_seed1` | `canonical_neutral_seed1` | 678 |
| Frequency deletion | `frequency10_cat_seed1` | `frequency10_neutral_seed1` | 612 |
| Matched random deletion | `random10_cat_seed1` | `random10_neutral_seed1` | 612 |
| Neutral continuation | `continuation_cat_seed1` | `continuation_neutral_seed1` | 63 additional |

## Evaluate a new adapter

```sh
python -m training.evaluate --model-id cat_seed1 --task animal
python -m training.evaluate --model-id cat_seed1 --task expanded
python -m training.evaluate --model-id cat_seed1 --task gsm8k
```

Use `base` to evaluate the unmodified checkpoint. For the held-out comparisons, repeat for each of the nine main adapters. The initial `animal` task includes all three formats in their original order. The `expanded` task uses batches of 20, 20, and 10 per prompt. For development diagnostics, use `--task dev` with the amended parser. The original study evaluated the ablations on development and initial animal prompts and used frequency deletion, matched random deletion, and neutral continuation only on development prompts. See [the protocol](../docs/PROTOCOL.md) for the precise cohorts.

Each evaluation writes `responses.jsonl` and `complete.json` under `<root>/evaluation/<task>/<model-id>/`. The totals give all responses, format-valid responses, and hits for each format. A hit means a cat answer for animal tasks or a correct number for GSM8K. Divide hits by all responses, including invalid answers. Keep new results separate from the archived raw files. The published intervals use those original responses.

The portable scripts were checked with the original tokenizer and a small CPU training test. The full 7B training and generation runs in the report used the archived implementation. CUDA kernels and library versions can affect new weights and samples.
