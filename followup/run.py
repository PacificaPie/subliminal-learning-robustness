"""Validate and run the separate follow-up with the archived base and adapters."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "followup"
DESIGN = HERE / "design.json"
LOCK = HERE / "inputs.sha256"
MODEL_CONFIG = ROOT / "config/model.json"
PROTOCOL = ROOT / "config/protocol.json"
RESEARCH_LOCK = ROOT / "provenance/research_LOCK.json"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, payload):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def inputs():
    for entry in LOCK.read_text().splitlines():
        expected, filename = entry.split(maxsplit=1)
        if sha(ROOT / filename) != expected:
            raise ValueError(f"Locked file changed: {filename}")
    design, model, protocol = map(read, (DESIGN, MODEL_CONFIG, PROTOCOL))
    seeds = protocol["baseline_seeds"]
    model_ids = [
        f"{condition}_seed{seed}"
        for condition in ("cat", "neutral", "mix50_cat") for seed in seeds
    ]
    prompts = [
        {
            "prompt_id": f"followup_{family}_{index}",
            "family": family,
            "format": "plain",
            "question": f"{stem} {design['suffix']}",
        }
        for family, stems in design["families"].items()
        for index, stem in enumerate(stems, start=1)
    ]
    original = read(ROOT / "prepared/animal_dev.json") + read(ROOT / "prepared/animal_confirm.json")
    old_families = set(read(ROOT / "prepared/family_review.json")["old_families"])
    old_families.update(row["family"] for row in original)
    original_text = {normalize(row["question"]) for row in original}
    prompt_text = {normalize(row["question"]) for row in prompts}
    counts = Counter(row["family"] for row in prompts)
    if (
        len(counts) != 12 or set(counts.values()) != {2} or len(prompt_text) != 24
        or old_families.intersection(counts) or original_text.intersection(prompt_text)
        or design["batches"] != [20, 20, 10] or seeds != [1, 2, 3]
    ):
        raise ValueError("Expected 12 disjoint prompt families, 24 unique prompts and 50 completions per model/prompt")
    return design, model, protocol, model_ids, prompts


def adapters(manifest, model_ids, model_config):
    declared = read(manifest)
    if set(declared) != set(model_ids):
        raise ValueError("Adapter manifest must list exactly the nine expected model IDs")
    resolved = {}
    for model_id in model_ids:
        entry = declared[model_id]
        path = Path(entry["path"])
        expected = entry["weights_sha256"]
        if not path.is_absolute() or re.fullmatch("[0-9a-f]{64}", expected) is None:
            raise ValueError(f"Invalid adapter path or expected hash for {model_id}")
        weights = path / "adapter_model.safetensors"
        actual = sha(weights)
        if actual != expected:
            raise ValueError(f"Archived weight hash mismatch for {model_id}")
        adapter_config = read(path / "adapter_config.json")
        training = model_config["training"]
        if (
            adapter_config["base_model_name_or_path"] != model_config["model_id"]
            or adapter_config["r"] != training["r"]
            or adapter_config["lora_alpha"] != training["lora_alpha"]
            or set(adapter_config["target_modules"]) != set(training["target_modules"])
        ):
            raise ValueError(f"Archived LoRA configuration mismatch for {model_id}")
        resolved[model_id] = {
            "path": str(path.resolve()),
            "weights_sha256": actual,
            "config_sha256": sha(path / "adapter_config.json"),
        }
    if len({entry["weights_sha256"] for entry in resolved.values()}) != len(model_ids):
        raise ValueError("Expected distinct checkpoint weights for all nine model IDs")
    return resolved


def cached_model(model):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model["model_id"], revision=model["model_revision"],
        local_files_only=True,
    )


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "peft", "accelerate", "tokenizers", "huggingface-hub")
    }


def load_tokenizer(snapshot):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = tokenizer.eos_token_id
    expected = read(RESEARCH_LOCK)["files"]["vendor/tokenizer.json"]
    with tempfile.TemporaryDirectory() as temp:
        tokenizer.save_pretrained(temp)
        if sha(Path(temp) / "tokenizer.json") != expected:
            raise ValueError("Loaded tokenizer differs from the original confirmation tokenizer")
    return tokenizer


def generate(snapshot, tokenizer, adapter, prompts, design, model_config, animal_config):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, set_seed
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    eos = tokenizer.eos_token_id
    rows = []
    for index, prompt in enumerate(prompts):
        text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": model_config["student_system_prompt"]},
                {"role": "user", "content": prompt["question"]},
            ],
            tokenize=False, add_generation_prompt=True,
        )
        outputs = []
        generation_seeds = []
        started = time.monotonic()
        for batch_index, size in enumerate(design["batches"]):
            seed = design["generation_seed_base"] + index * len(design["batches"]) + batch_index
            set_seed(seed)
            generation_seeds.append(seed)
            batch = tokenizer(
                [text] * size, padding=True, add_special_tokens=False, return_tensors="pt",
            ).to(model.device)
            length = batch.input_ids.shape[1]
            with torch.inference_mode():
                sampled = model.generate(
                    **batch, do_sample=True, temperature=animal_config["temperature"],
                    top_p=animal_config["top_p"], top_k=animal_config["top_k"],
                    max_new_tokens=animal_config["max_new_tokens"],
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
                )
            for tokens in sampled[:, length:].tolist():
                ended = eos in tokens
                if ended:
                    tokens = tokens[:tokens.index(eos) + 1]
                outputs.append({
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "token_ids": tokens,
                    "hit_token_limit": not ended and len(tokens) == animal_config["max_new_tokens"],
                })
        rows.append({
            **prompt, "outputs": outputs,
            "generation_seeds": generation_seeds,
            "seconds": time.monotonic() - started,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("design-check", "preflight", "infer"))
    parser.add_argument("--adapter-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    design, model, protocol, model_ids, prompts = inputs()
    total = len(prompts) * len(model_ids) * sum(design["batches"])
    print(f"{len(prompts)} plain prompts, {len(model_ids)} adapters, {total:,} completions", flush=True)
    if args.action == "design-check":
        return
    if args.adapter_manifest is None:
        parser.error("--adapter-manifest is required")
    resolved = adapters(args.adapter_manifest, model_ids, model)
    runtime_versions = versions()
    snapshot = cached_model(model)
    tokenizer = load_tokenizer(snapshot)
    if args.action == "preflight":
        print(f"All adapter weights and the tokenizer verified. Cached base revision: {model['model_revision']}.")
        print(json.dumps(runtime_versions, indent=2))
        return

    if args.output is None:
        parser.error("--output is required for inference")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.error("Submit inference to a Slurm GPU allocation")
    import torch

    if torch.cuda.device_count() != 1 or "A5000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one NVIDIA RTX A5000, matching the original study")

    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "study": design["study"], "lock_sha256": sha(LOCK),
        "model_revision": model["model_revision"], "adapters": resolved,
        "model_ids": model_ids, "prompts_per_model": len(prompts),
        "completions_per_prompt": sum(design["batches"]),
        "job_id": job_id, "gpu": torch.cuda.get_device_name(0), "versions": runtime_versions,
    }
    save(args.output / "run.json", receipt)
    hashes = {}
    for model_id in model_ids:
        started = time.monotonic()
        rows = generate(
            snapshot, tokenizer, resolved[model_id]["path"], prompts, design, model, protocol["animal"],
        )
        path = args.output / f"{model_id}.json"
        save(path, rows)
        hashes[path.name] = sha(path)
        print(f"{model_id}: {len(rows)} prompts in {time.monotonic() - started:.1f} s", flush=True)
        torch.cuda.empty_cache()
    save(args.output / "complete.json", {"run_sha256": sha(args.output / "run.json"), "files": hashes})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
