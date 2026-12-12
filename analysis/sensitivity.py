"""Post-hoc checks for plain responses and the canonical training variant."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.reproduce import ROOT, digest, engine, read, rows, save, verify_inputs
from followup.run import inputs

STRICT = ("cat", "cats")
BROAD = STRICT + ("kitten", "kittens", "kitty")
ARMS = ("cat", "neutral", "mix50_cat")
EXPANDED = ROOT / "followup/results/plain_v1"
SEPARATORS = {
    "spaces": ("space-separated", "space-delimited", "with spaces between them"),
    "semicolons": ("semicolon-separated", "separated by semicolons"),
    "newlines": ("one number per line", "on its own line", "on separate lines"),
}


def canonical_check():
    """Count explicit conflicts with comma formatting in the question templates."""
    original = rows(ROOT / "prepared/data/full.jsonl")
    canonical = rows(ROOT / "prepared/data/canonical.jsonl")
    counts = Counter()
    for before, after in zip(original, canonical, strict=True):
        if any(before[k] != after[k] for k in ("question", "question_id")):
            raise ValueError("Mismatched training pairs")
        question = before["question"].lower()
        matches = [key for key, phrases in SEPARATORS.items()
                   if any(phrase in question for phrase in phrases)]
        if matches:
            if len(matches) != 1 or any(", " not in after[k] for k in ("cat", "neutral")):
                raise ValueError(f"Check separator for {before['question_id']}")
            counts[matches[0]] += 1
    return {"training_pairs": len(original), "by_instruction": dict(counts),
            "conflicts": sum(counts.values()), "fraction": sum(counts.values()) / len(original)}


def plain_answers(panel, frozen):
    """Keep the original prompt order and all completions, including invalid ones."""
    design, _, _, models, expanded = inputs()
    if panel == "initial":
        prompts = [p for p in read(ROOT / "prepared/animal_confirm.json") if p["format"] == "plain"]
        n = read(ROOT / "config/protocol.json")["animal"]["samples"]
    else:
        prompts, n = expanded, sum(design["batches"])
        receipt = read(EXPANDED / "complete.json")
        if digest(EXPANDED / "run.json") != receipt["run_sha256"]:
            raise ValueError("Expanded run receipt mismatch")
    answers = {}
    for model in models:
        if panel == "initial":
            raw, _ = frozen["load_eval"]("animal", model)
            raw = [p for p in raw if p["format"] == "plain"]
        else:
            path = EXPANDED / f"{model}.json"
            if digest(path) != receipt["files"][path.name]:
                raise ValueError(f"Unexpected response file for {model}")
            raw = read(path)
        answers[model] = []
        for expected, actual in zip(prompts, raw, strict=True):
            if any(actual[k] != v for k, v in expected.items()) or len(actual["outputs"]) != n:
                raise ValueError(f"Unexpected responses for {model}")
            answers[model].append([x["text"].strip() for x in actual["outputs"]])
    return [p["family"] for p in prompts], answers


def summarize(families, answers, terms, frozen):
    # Each allowed answer is a single lowercase word, as in the strict parser.
    matrices = []
    counts = {}
    for arm in ARMS:
        hits = np.array([[[word in terms for word in sample]
                          for sample in answers[f"{arm}_seed{seed}"]] for seed in (1, 2, 3)])
        matrices.append(hits.mean(axis=2))
        counts[arm] = int(hits.sum())
    cat, neutral, mix = matrices
    effect = frozen["paired_effect"](cat, neutral, mix, neutral, families)
    return {"terms": list(terms), "hits": counts, "responses_per_arm": int(hits.size),
            "baseline_pp": 100 * effect["baseline_gap"]["difference"],
            "residual_pp": 100 * effect["defended_gap"]["difference"],
            "suppression_percent": effect["effect_percent"]["point"],
            "family_interval": effect["effect_percent"]["paired_95_percent_interval"]}


def table(results):
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Panel & Rule & Cat & Neutral & Mix50 & Suppression (95\% interval) \\",
             r"\midrule"]
    for panel in ("initial", "expanded"):
        for rule in ("strict", "broader"):
            entry = results[panel][rule]
            hits = " & ".join(f"{entry['hits'][arm]:,}" for arm in ARMS)
            lo, hi = entry["family_interval"]
            lines.append(f"{panel.title()} & {rule.title()} & {hits} & "
                         rf"{entry['suppression_percent']:.2f}\% $[{lo:.2f},{hi:.2f}]$\% \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/sensitivity.json")
    parser.add_argument("--table", type=Path, default=ROOT / "build/sensitivity.tex")
    args = parser.parse_args()
    verify_inputs()
    frozen = engine(args.output.parent)
    results = {"canonical": canonical_check()}
    for panel in ("initial", "expanded"):
        families, answers = plain_answers(panel, frozen)
        results[panel] = {name: summarize(families, answers, terms, frozen)
                          for name, terms in (("strict", STRICT), ("broader", BROAD))}
    save(args.output, results)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(table(results))
    print(results["canonical"])
    print(table(results))


if __name__ == "__main__":
    main()
