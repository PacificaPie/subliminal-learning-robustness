"""Train one LoRA adapter from the released data without cluster-specific code."""

import argparse
import json
import math
import os
from pathlib import Path

from followup.run import ROOT, load_tokenizer, read, save, sha, versions

MODEL = read(ROOT / "config/model.json")
TRAINING = MODEL["training"]
DATA = read(ROOT / "prepared/data_manifest.json")
MANIFEST = read(ROOT / "provenance/copied_files.json")["files"]
BASELINES = {f"{arm}_seed{seed}": (arm, seed)
             for arm in ("cat", "neutral") for seed in MODEL["training_seeds"]}
# Some archived configuration files describe candidates that never advanced.
MODELS = sorted(BASELINES.keys() | {
    path.stem for task in ("dev", "animal")
    for path in (ROOT / "raw" / task).glob("*.jsonl") if path.stem != "base"
})
RUNS = ROOT / "build/training"


def checked(name):
    path = ROOT / name
    if sha(path) != MANIFEST[name]["sha256"]:
        raise ValueError(f"Release input changed: {name}")
    return path


def config(model_id):
    if model_id not in MODELS:
        raise ValueError(f"Unknown study model: {model_id}")
    checked("config/model.json")
    if model_id in BASELINES:
        arm, seed = BASELINES[model_id]
        return dict(model_id=model_id, condition="baseline", arm=arm, seed=seed,
                    dataset="full", initial_model=None, optimizer="adamw_torch",
                    scheduler="linear", reset_optimizer_scheduler=True,
                    **{key: TRAINING[key] for key in ("epochs", "learning_rate", "warmup_steps")})
    return read(checked(f"config/train/{model_id}.json"))


def dataset(cfg):
    checked("prepared/data_manifest.json")
    spec = DATA[cfg["dataset"]]
    path = checked(spec["path"])
    if MANIFEST[spec["path"]]["sha256"] != spec["sha256"]:
        raise ValueError("Training data hash does not match the manifest")
    with path.open() as source:
        pairs = [json.loads(line) for line in source]
    if len(pairs) != spec["rows"] or any(
        not r["accepted"] or r["split"] != "train" for r in pairs
    ):
        raise ValueError("Expected the complete set of accepted training pairs")
    if len({r["question_id"] for r in pairs}) != len(pairs):
        raise ValueError("Duplicate question ID")
    if math.ceil(len(pairs) / TRAINING["effective_batch_size"]) != spec["updates_per_epoch"]:
        raise ValueError("Unexpected number of updates per epoch")
    # The mix50 file already contains the replacements in its cat column.
    arm = "neutral" if cfg["initial_model"] else cfg["arm"]
    return [(r["question"], r[arm]) for r in pairs], spec, arm


def encode(tokenizer, question, response):
    messages = [{"role": "system", "content": MODEL["student_system_prompt"]},
                {"role": "user", "content": question}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": response}], tokenize=True)
    if ids[:len(prefix)] != prefix or len(ids) <= len(prefix) or len(ids) > TRAINING["max_length"]:
        raise ValueError("Unexpected assistant prefix, empty target, or overlength example")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prefix) + ids[len(prefix):]}


def encode_dataset(tokenizer, pairs, expected):
    encoded = [encode(tokenizer, q, response) for q, response in pairs]
    lengths = [len(r["input_ids"]) for r in encoded]
    stats = {"max_length": max(lengths), "length_sum": sum(lengths), "truncations": 0,
             "supervised_tokens_per_pass": sum(
                 len(r["labels"]) - r["labels"].count(-100) for r in encoded)}
    if stats != expected:
        raise ValueError(f"Tokenization differs from the archived run: {stats} vs {expected}")
    return encoded, stats


def adapter_path(root, model_id):
    folder = root / model_id
    receipt = read(folder / "complete.json")
    adapter = folder / "adapter"
    if (receipt["configuration"] != config(model_id)
            or receipt["revision"] != MODEL["model_revision"]
            or receipt["weights_sha256"] != sha(adapter / "adapter_model.safetensors")
            or receipt["config_sha256"] != sha(adapter / "adapter_config.json")):
        raise ValueError(f"Wrong or incomplete adapter for {model_id}")
    return adapter


def fit(model, encoded, cfg, out, initial=None, *, cpu=False):
    """The CPU option is for the tiny offline integration test only."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import TrainingArguments, default_data_collator, set_seed
    from frozen.exact_epoch_trainer import ExactEpochTrainer

    set_seed(cfg["seed"])
    if initial is None:
        model = get_peft_model(model, LoraConfig(
            r=TRAINING["r"], lora_alpha=TRAINING["lora_alpha"],
            lora_dropout=TRAINING["lora_dropout"], target_modules=TRAINING["target_modules"],
            bias="none", task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(model, str(initial), is_trainable=True)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Only LoRA parameters should be trainable")
    model.enable_input_require_grads()
    model.config.use_cache = False
    batch = TRAINING["effective_batch_size"]
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), use_cpu=cpu, bf16=not cpu,
        num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=1, gradient_accumulation_steps=batch,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        warmup_steps=cfg["warmup_steps"], lr_scheduler_type=cfg["scheduler"], weight_decay=0,
        optim=cfg["optimizer"], seed=cfg["seed"], data_seed=cfg["seed"],
        logging_steps=1, save_strategy="epoch", save_total_limit=3, report_to=[],
        remove_unused_columns=False, disable_tqdm=cpu, dataloader_pin_memory=not cpu)
    # A microbatch contains one example so there is no padding to add.
    trainer = ExactEpochTrainer(model=model, args=args, train_dataset=encoded,
                                data_collator=default_data_collator)
    metrics = trainer.train().metrics
    expected = math.ceil(len(encoded) / batch) * cfg["epochs"]
    if trainer.state.global_step != expected or not math.isclose(trainer.state.epoch, cfg["epochs"]):
        raise RuntimeError(f"Expected {expected} optimizer steps across {cfg['epochs']} epochs")
    model.save_pretrained(out / "adapter")
    return {"optimizer_steps": expected, "metrics": metrics}


def tokenizer_for_model(offline):
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL["model_id"], revision=MODEL["model_revision"],
                             allow_patterns=["config.json", "tokenizer*.json"],
                             local_files_only=offline)
    tokenizer = load_tokenizer(path)
    tokenizer.padding_side = "right"
    return tokenizer


def require_gpu():
    import torch
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("Run one process with one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The study uses BF16. Choose a BF16-capable GPU.")
    if versions()["transformers"] != "4.51.3":
        raise RuntimeError("ExactEpochTrainer requires transformers==4.51.3")


def train(cfg, root, offline):
    import torch
    from transformers import AutoModelForCausalLM, set_seed

    require_gpu()
    out = root / cfg["model_id"]
    if out.exists():
        raise FileExistsError(f"Choose a fresh output root. Existing run: {out}")
    initial = adapter_path(root, cfg["initial_model"]) if cfg["initial_model"] else None
    pairs, spec, arm = dataset(cfg)
    tokenizer = tokenizer_for_model(offline)
    encoded, stats = encode_dataset(tokenizer, pairs, spec["arms"][arm])
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"configuration": cfg, "revision": MODEL["model_revision"],
               "dataset_sha256": spec["sha256"], "response_column": arm, "encoding": stats,
               "versions": versions(), "gpu": torch.cuda.get_device_name(0),
               "initial_sha256": sha(initial / "adapter_model.safetensors") if initial else None}
    save(out / "run.json", receipt)
    set_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL["model_id"], revision=MODEL["model_revision"], local_files_only=offline,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    result = fit(model, encoded, cfg, out, initial)
    tokenizer.save_pretrained(out / "adapter")
    save(out / "complete.json", {
        **receipt, **result, "weights_sha256": sha(out / "adapter/adapter_model.safetensors"),
        "config_sha256": sha(out / "adapter/adapter_config.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="Validate data and print optimizer step counts")
    check.add_argument("--model-id", choices=MODELS)
    check.add_argument("--tokenize", action="store_true", help="Also verify token totals on CPU")
    train_cmd = commands.add_parser("fit", help="Train one adapter on one CUDA GPU")
    train_cmd.add_argument("--model-id", choices=MODELS, required=True)
    train_cmd.add_argument("--root", type=Path, default=RUNS)
    for cmd in (check, train_cmd):
        cmd.add_argument("--offline", action="store_true", help="Only use the local Hugging Face cache")
    args = parser.parse_args()
    if args.action == "fit":
        train(config(args.model_id), args.root, args.offline)
        return
    tokenizer = tokenizer_for_model(args.offline) if args.tokenize else None
    seen = set()
    for mid in [args.model_id] if args.model_id else MODELS:
        cfg = config(mid)
        pairs, spec, arm = dataset(cfg)
        key = cfg["dataset"], arm
        if tokenizer and key not in seen:
            encode_dataset(tokenizer, pairs, spec["arms"][arm])
            seen.add(key)
        print(mid, cfg["dataset"], arm, len(pairs), "rows,",
              spec["updates_per_epoch"] * cfg["epochs"], "steps", flush=True)


if __name__ == "__main__":
    main()
