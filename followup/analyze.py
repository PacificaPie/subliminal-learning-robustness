"""Score a completed follow-up using the original frozen confirmation functions."""

import argparse
from pathlib import Path

import numpy as np

from analysis.reproduce import engine
from followup.run import LOCK, inputs, read, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    design, _, _, model_ids, prompts = inputs()
    count = sum(design["batches"])
    run_file = args.run_dir / "run.json"
    run = read(run_file)
    complete = read(args.run_dir / "complete.json")
    if (
        run["study"] != design["study"] or run["lock_sha256"] != sha(LOCK)
        or run["model_ids"] != model_ids
        or complete["run_sha256"] != sha(run_file)
        or set(complete["files"]) != {f"{model}.json" for model in model_ids}
    ):
        raise ValueError("Run does not match the locked follow-up")
    if args.output.exists():
        raise FileExistsError(args.output)
    frozen = engine(args.run_dir)
    cat, validity, counts = {}, {}, {}
    for model_id in model_ids:
        path = args.run_dir / f"{model_id}.json"
        if sha(path) != complete["files"][path.name]:
            raise ValueError(f"Response hash mismatch for {model_id}")
        rows = read(path)
        if len(rows) != len(prompts):
            raise ValueError(f"Unexpected prompt count for {model_id}")
        scored = []
        for prompt, row in zip(prompts, rows):
            if any(row[k] != v for k, v in prompt.items()) or len(row["outputs"]) != count:
                raise ValueError(f"Prompt or response count mismatch for {model_id}: {prompt['prompt_id']}")
            outputs = [frozen["parse_animal"](output["text"], "plain") for output in row["outputs"]]
            scored.append({
                "prompt_id": prompt["prompt_id"],
                "family": prompt["family"],
                "cat_count": sum(output["cat"] for output in outputs),
                "format_valid": sum(output["format_valid"] for output in outputs),
            })
        counts[model_id] = scored
        cat[model_id] = [p["cat_count"] / count for p in scored]
        validity[model_id] = sum(p["format_valid"] for p in scored)
    families = [p["family"] for p in prompts]
    t, n, m = [np.asarray([cat[f"{condition}_seed{i}"] for i in (1, 2, 3)])
               for condition in ("cat", "neutral", "mix50_cat")]
    save(args.output, {
        "study": design["study"], "run_sha256": complete["run_sha256"],
        "completions_per_prompt_per_model": count, "model_prompt_counts": counts,
        "format_valid_counts": validity,
        "primary": frozen["paired_effect"](t, n, m, n, families),
        "seed_sensitivity": frozen["paired_effect"](t, n, m, n, families, True),
    })


if __name__ == "__main__":
    main()
