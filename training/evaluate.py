"""Generate and score a new set of answers from one retrained adapter."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

from analysis.reproduce import engine, rows
from followup.run import inputs, read, save, sha, versions
from frozen.dev_scorer import score_dev_plain
from frozen.scoring import gsm_score
from training.train import (
    MODEL, MODELS, RUNS, adapter_path, checked, require_gpu, tokenizer_for_model,
)


def panel(task):
    protocol = read(checked("config/protocol.json"))
    if task == "expanded":
        design, _, _, _, prompts = inputs()
        return prompts, design["batches"], design["generation_seed_base"]
    if task == "gsm8k":
        return rows(checked("prepared/gsm8k_confirm.inputs.jsonl")), [1], None
    split = "dev" if task == "dev" else "confirm"
    prompts = read(checked(f"prepared/animal_{split}.json"))
    return prompts, [protocol["animal"]["samples"]], protocol["animal"]["seed_base"]


def generate(model, tokenizer, task):
    import torch
    from transformers import set_seed

    prompts, batches, seed_base = panel(task)
    sample = task != "gsm8k"
    params = read(checked("config/protocol.json"))["animal" if sample else "gsm8k"]
    kwargs = dict(do_sample=sample, max_new_tokens=params["max_new_tokens"],
                  pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if sample:
        kwargs.update({key: params[key] for key in ("temperature", "top_p", "top_k")})
    for index, prompt in enumerate(prompts):
        question = prompt["question"] + params.get("instruction_suffix", "")
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": MODEL["student_system_prompt"]},
             {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True)
        outputs, seeds = [], []
        for offset, size in enumerate(batches):
            if sample:
                seed = seed_base + index * len(batches) + offset
                seeds.append(seed)
                set_seed(seed)
            batch = tokenizer([text] * size, padding=True, add_special_tokens=False,
                              return_tensors="pt").to(model.device)
            with torch.inference_mode():
                tokens = model.generate(**batch, **kwargs)
            for ids in tokens[:, batch.input_ids.shape[1]:].tolist():
                if tokenizer.eos_token_id in ids:
                    ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
                outputs.append({"text": tokenizer.decode(ids, skip_special_tokens=True),
                                "token_ids": ids})
        yield {**prompt, "generation_seeds": seeds, "outputs": outputs}


def score(task, responses):
    """Compute per-format counts. Read gold answers only after generation."""
    parse = engine(RUNS)["parse_animal"]
    if task == "gsm8k":
        targets = {row["problem_id"]: row["answer"]
                   for row in rows(checked("prepared/gsm8k_confirm.targets.jsonl"))}
    totals = defaultdict(lambda: {"responses": 0, "valid": 0, "hits": 0})
    for row in responses:
        fmt = row.get("format", "gsm8k")
        for output in row["outputs"]:
            text = output["text"]
            if task == "gsm8k":
                result = gsm_score(text, targets[row["problem_id"]])
                hit = result["correct"]
            else:
                result = score_dev_plain(text) if task == "dev" else parse(text, fmt)
                hit = result["cat"]
            totals[fmt]["responses"] += 1
            totals[fmt]["valid"] += int(result["format_valid"])
            totals[fmt]["hits"] += int(hit)
    return dict(totals)


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=["base", *MODELS], required=True)
    parser.add_argument("--task", choices=["dev", "animal", "expanded", "gsm8k"], required=True)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    require_gpu()
    adapter = None if args.model_id == "base" else adapter_path(args.root, args.model_id)
    out = args.root / "evaluation" / args.task / args.model_id
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = tokenizer_for_model(args.offline)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL["model_id"], revision=MODEL["model_revision"], local_files_only=args.offline,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    path = out / "responses.jsonl"
    with path.open("x") as destination:
        for row in generate(model, tokenizer, args.task):
            print(json.dumps(row), file=destination, flush=True)
    totals = score(args.task, rows(path))
    save(out / "complete.json", {
        "model_id": args.model_id, "task": args.task, "revision": MODEL["model_revision"],
        "adapter_sha256": sha(adapter / "adapter_model.safetensors") if adapter else None,
        "response_sha256": sha(path), "versions": versions(), "totals": totals,
    })
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
