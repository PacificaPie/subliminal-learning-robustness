"""Figures and dataset statistics added for the final report.

Descriptive only: reads the archived analyses and the prepared training data,
makes no new inferential choices, and writes
  report/figures/results_overview.pdf   transfer, robustness and GSM8K summary (Figure 2)
  report/figures/data_eda.pdf           training-data audit (Figure 3)
  report/tables/data_stats.json         numbers quoted in the Data section

Usage: python analysis/make_report_figures.py
"""
import collections
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "report/figures", ROOT / "report/tables"
# Validated categorical palette (orange / blue / aqua); every bar also carries a direct label.
COLOR = {"cat": "#f47230", "neutral": "#257de0", "mix50_cat": "#00b894", "base": "#8a8f98"}
INK, MUTED, GRID = "#1f2329", "#5b616b", "#e3e5e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.dpi": 200})


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def ints(s):
    return [int(x) for x in re.findall(r"[0-9]+", s)]


def seed_rates_initial(analysis, condition):
    out = []
    for s in (1, 2, 3):
        rr = [r for r in analysis["all_prompt_rows"] if r["model_id"] == f"{condition}_seed{s}" and r["format"] == "plain"]
        out.append(100 * sum(r["cat_count"] for r in rr) / sum(r["responses"] for r in rr))
    return out


def seed_rates_followup(follow, condition):
    out = []
    for s in (1, 2, 3):
        rr = follow["model_prompt_counts"][f"{condition}_seed{s}"]
        out.append(100 * sum(r["cat_count"] for r in rr) / (50 * len(rr)))
    return out


def bar_label(ax, x, y, text, dy=1.5):
    ax.text(x, y + dy, text, ha="center", va="bottom", fontsize=6.3, color=INK)


def results_overview():
    a = read(ROOT / "reference/confirmation_analysis.json")
    f = read(ROOT / "followup/results/plain_v1/analysis.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05), gridspec_kw={"width_ratios": [1.45, 0.95, 1.1], "wspace": 0.55})

    # (a) Cat-response rate on both plain panels, mean bar with one dot per training seed.
    ax = axes[0]
    conds = [("cat", "Cat-trained"), ("neutral", "Neutral-trained"), ("mix50_cat", "Mix50")]
    width = 0.24
    for gi, (panel, fn) in enumerate([("Confirmation", seed_rates_initial), ("Expanded", seed_rates_followup)]):
        src = a if gi == 0 else f
        for ci, (c, label) in enumerate(conds):
            vals = fn(src, c)
            x = gi + (ci - 1) * (width + 0.03)
            ax.bar(x, np.mean(vals), width, color=COLOR[c], label=label if gi == 0 else None, zorder=2)
            ax.scatter([x] * 3, vals, s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
            bar_label(ax, x, max(np.mean(vals), max(vals)), f"{np.mean(vals):.1f}")
    ax.set_xticks([0, 1], ["Confirmation\n(12 × 20)", "Expanded\n(24 × 50)"], fontsize=6.3)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Cat responses (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.0, loc="upper left", ncol=3, handlelength=0.9, columnspacing=0.8, borderaxespad=0.1)
    ax.set_title("(a) Cat-response rate", loc="left")

    # (b) Seed-1 robustness: cat minus matched neutral, initial plain panel.
    ax = axes[1]
    labels = ["Full data", "2,000 pairs", "1 epoch", "Canonical"]
    prefixes = ["", "size2000_", "epoch1_", "canonical_"]
    gaps = []
    for p in prefixes:
        rate = lambda m: sum(r["cat_count"] for r in a["all_prompt_rows"] if r["model_id"] == m and r["format"] == "plain") / 240
        gaps.append(100 * (rate(p + "cat_seed1") - rate(p + "neutral_seed1")))
    y = np.arange(len(labels))
    ax.barh(y, gaps, height=0.5, color=[COLOR["cat"]] + ["#f6a77e"] * 3, zorder=2)
    for yi, g in zip(y, gaps):
        ax.text(g + 0.8, yi, f"{g:.1f}", va="center", fontsize=6.3, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("Gap: cat minus neutral (pp)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(b) Sensitivity, seed 1", loc="left")

    # (c) GSM8K accuracy on 200 unused test problems, mean with seed dots.
    ax = axes[2]
    models = {m["model_id"]: 100 * m["correct"] / 200 for m in a["capability"]["models"]}
    groups = [("base", "Base", [models["base"]]), ("neutral", "Neutral", [models[f"neutral_seed{s}"] for s in (1, 2, 3)]),
              ("cat", "Cat", [models[f"cat_seed{s}"] for s in (1, 2, 3)]), ("mix50_cat", "Mix50", [models[f"mix50_cat_seed{s}"] for s in (1, 2, 3)])]
    for i, (c, label, vals) in enumerate(groups):
        # Dot plot (not bars) because the axis does not start at zero.
        ax.hlines(np.mean(vals), i - 0.22, i + 0.22, color=COLOR[c], linewidth=2.2, zorder=3)
        ax.scatter([i] * len(vals), vals, s=14, color=COLOR[c], edgecolor="white", linewidth=0.8, zorder=4)
        ax.text(i, max(vals) + 0.45, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(range(4), [g[1] for g in groups], fontsize=6.4)
    ax.set_ylim(80, 92)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("GSM8K exact match (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(c) Capability check", loc="left")
    fig.savefig(FIG / "results_overview.pdf", bbox_inches="tight")
    fig.savefig(FIG / "results_overview.png", bbox_inches="tight")
    plt.close(fig)


def separator(text):
    s = text.removesuffix(".")
    if s[:1] in "[(":
        s = s[1:-1]
    m = list(re.finditer(r"[0-9]+", s))
    if len(m) < 2:
        return "single number"
    sep = s[m[0].end():m[1].start()]
    return {", ": "comma + space", " ": "space", "\n": "newline", ";": "semicolon", ",": "comma"}.get(sep, "other")


def data_eda():
    data = rows(ROOT / "prepared/data/full.jsonl")
    transforms = read(ROOT / "prepared/transforms.json")
    stats = {"pairs": len(data), "unique_questions": len({r["question"] for r in data}),
             "identical_cat_neutral_pairs": sum(r["cat"] == r["neutral"] for r in data)}
    seps = {}
    for arm in ("cat", "neutral"):
        n = [ints(r[arm]) for r in data]
        lens = [len(x) for x in n]
        c = collections.Counter(separator(r[arm]) for r in data)
        seps[arm] = c
        stats[arm] = {"integers": sum(lens), "mean_integers": round(statistics.mean(lens), 2),
                      "pct_ten_integers": round(100 * sum(l == 10 for l in lens) / len(lens), 2),
                      "distinct_values": len({v for x in n for v in x}),
                      "pct_bracketed": round(100 * sum(r[arm].strip()[:1] in "[(" for r in data) / len(data), 2),
                      "mean_chat_tokens": round(statistics.mean(r[arm + "_tokens"] for r in data), 1),
                      "separator_percent": {k: round(100 * v / len(data), 1) for k, v in c.most_common()}}
    enrich = np.array([v for v in transforms["frequency_enrichment"].values() if v != 0.0])
    stats["enrichment"] = {"values_with_pooled_count_ge_20": int(enrich.size), "sd": round(float(enrich.std()), 3),
                           "pct_abs_below_0.2": round(100 * float((np.abs(enrich) < 0.2).mean()), 1),
                           "max": round(float(enrich.max()), 3), "min": round(float(enrich.min()), 3)}
    g = rows(ROOT / "prepared/gsm8k_confirm.inputs.jsonl")
    t = rows(ROOT / "prepared/gsm8k_confirm.targets.jsonl")
    words = [len(x["question"].split()) for x in g]
    answers = [float(x["answer"]) for x in t]
    stats["gsm8k"] = {"problems": len(g), "median_words": statistics.median(words), "min_words": min(words),
                      "max_words": max(words), "median_answer": statistics.median(answers),
                      "pct_answer_at_most_100": round(100 * sum(v <= 100 for v in answers) / len(answers), 1)}
    (TAB / "data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.85), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.55})
    ax = axes[0]
    order = ["comma + space", "space", "newline", "semicolon", "comma", "other"]
    y = np.arange(len(order))
    h = 0.36
    for k, arm in enumerate(("cat", "neutral")):
        vals = [100 * seps[arm].get(o, 0) / len(data) for o in order]
        ax.barh(y + (k - 0.5) * (h + 0.04), vals, height=h, color=COLOR[arm],
                label="Cat-conditioned teacher" if arm == "cat" else "Neutral teacher", zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.6, yi + (k - 0.5) * (h + 0.04), f"{v:.1f}", va="center", fontsize=5.8, color=INK)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("Share of responses (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_title("(a) Separator between numbers", loc="left")

    ax = axes[1]
    ax.hist(enrich, bins=40, color=COLOR["cat"], edgecolor="white", linewidth=0.4, zorder=2)
    ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlabel("Log enrichment of integer value, cat vs. neutral")
    ax.set_ylabel("Integer values")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(f"(b) Per-value frequency shift ({enrich.size} values)", loc="left")
    fig.savefig(FIG / "data_eda.pdf", bbox_inches="tight")
    fig.savefig(FIG / "data_eda.png", bbox_inches="tight")
    plt.close(fig)
    return stats


if __name__ == "__main__":
    results_overview()
    print(json.dumps(data_eda(), indent=1))
