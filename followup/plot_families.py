"""Plot the paired plain-format gaps for the expanded prompt families."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(analysis_path, output_path):
    data = json.loads(analysis_path.read_text())
    completions = data["completions_per_prompt_per_model"]
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for adapter, prompts in data["model_prompt_counts"].items():
        condition = adapter.rsplit("_seed", 1)[0]
        for row in prompts:
            total = counts[row["family"]][condition]
            total[0] += row["cat_count"]
            total[1] += completions
    gaps = []
    for family, arms in counts.items():
        cat, neutral, mix50 = (100 * arms[arm][0] / arms[arm][1]
                              for arm in ("cat", "neutral", "mix50_cat"))
        gaps.append((family.replace("_", " ").capitalize(), cat - neutral, mix50 - neutral))
    gaps.sort(key=lambda row: row[1])

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.1), sharey=True)
    fig.subplots_adjust(left=0.26, right=0.98, bottom=0.16, top=0.89, wspace=0.19)
    for ax, index, title, color in zip(
            axes, (1, 2), ("Cat-trained minus neutral", "Mix50 minus neutral"), ("#17456E", "#9A4200")):
        ax.axvline(0, color="#697580", linewidth=0.65, zorder=1)
        ax.scatter([row[index] for row in gaps], range(len(gaps)), color=color, s=16, zorder=2)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("Gap (percentage points)", fontsize=8)
        ax.grid(axis="x", color="#E5E9ED", linewidth=0.55)
        ax.tick_params(length=0, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(gaps)), [row[0] for row in gaps])
    axes[0].set_xlim(-4, 101)
    axes[0].set_xticks([0, 25, 50, 75, 100])
    axes[1].set_xlim(-4.5, 4.5)
    axes[1].set_xticks([-4, -2, 0, 2, 4])
    fig.savefig(output_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_json", type=Path)
    parser.add_argument("output_pdf", type=Path)
    args = parser.parse_args()
    plot(args.analysis_json, args.output_pdf)


if __name__ == "__main__":
    main()
