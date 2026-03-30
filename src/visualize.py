"""Generate visualizations for the experiment results."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns


def load_data():
    df = pd.read_csv("results/scored_results.csv")
    with open("results/statistics.json") as f:
        stats = json.load(f)
    return df, stats


def plot_final_scores_comparison(df, stats):
    """Bar chart comparing final AI detection scores across conditions."""
    desc = stats["descriptive"]
    conditions = ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]
    labels = ["Baseline\n(raw LLM)", "Single-shot\nhumanize", "Recursive\nparaphrase", "Generic\nbullying", "Specific\nbullying"]
    colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#27ae60"]

    means = [desc[c]["mean"] for c in conditions if c in desc]
    stds = [desc[c]["std"] for c in conditions if c in desc]
    actual_labels = [labels[i] for i, c in enumerate(conditions) if c in desc]
    actual_colors = [colors[i] for i, c in enumerate(conditions) if c in desc]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(actual_labels, means, yerr=stds, capsize=5, color=actual_colors,
                  edgecolor="black", linewidth=0.5, alpha=0.85)

    ax.set_ylabel("AI Detection Score (0=human, 1=AI)", fontsize=12)
    ax.set_title("AI Detection Scores by Condition (Final Iteration)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Detection threshold")
    ax.legend(fontsize=10)

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig("results/plots/final_scores_comparison.png", dpi=150)
    plt.close()
    print("Saved: results/plots/final_scores_comparison.png")


def plot_iteration_trajectory(df):
    """Line plot showing how AI detection score changes across iterations."""
    fig, ax = plt.subplots(figsize=(10, 6))

    condition_map = {
        "recursive": ("Recursive Paraphrase", "#3498db", "s"),
        "generic_bully": ("Generic Bullying", "#2ecc71", "o"),
        "specific_bully": ("Specific Bullying", "#27ae60", "^"),
    }

    for cond, (label, color, marker) in condition_map.items():
        cond_df = df[df["condition"] == cond]
        if cond_df.empty:
            continue
        iter_stats = cond_df.groupby("iteration")["ai_score"].agg(["mean", "std"])
        ax.errorbar(iter_stats.index, iter_stats["mean"], yerr=iter_stats["std"],
                    label=label, color=color, marker=marker, markersize=8,
                    linewidth=2, capsize=4)

    # Add horizontal lines for non-iterative conditions
    for cond, label, color, ls in [
        ("baseline", "Baseline (raw LLM)", "#e74c3c", "--"),
        ("single_shot", "Single-shot humanize", "#f39c12", "-."),
    ]:
        cond_df = df[df["condition"] == cond]
        if not cond_df.empty:
            mean = cond_df["ai_score"].mean()
            ax.axhline(y=mean, color=color, linestyle=ls, alpha=0.7, label=f"{label} ({mean:.3f})")

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("AI Detection Score (0=human, 1=AI)", fontsize=12)
    ax.set_title("AI Detection Score Across Iterations", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xticks(range(int(df[df["condition"].isin(condition_map.keys())]["iteration"].max()) + 1))

    plt.tight_layout()
    plt.savefig("results/plots/iteration_trajectory.png", dpi=150)
    plt.close()
    print("Saved: results/plots/iteration_trajectory.png")


def plot_score_distributions(df):
    """Violin/box plot of score distributions for each condition's final output."""
    # Get final iteration for each condition
    final_rows = []
    for cond in df["condition"].unique():
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            final_rows.append(cond_df)
        else:
            max_iter = cond_df["iteration"].max()
            final_rows.append(cond_df[cond_df["iteration"] == max_iter])

    final_df = pd.concat(final_rows)

    label_map = {
        "baseline": "Baseline",
        "single_shot": "Single-shot",
        "recursive": "Recursive",
        "generic_bully": "Generic\nBullying",
        "specific_bully": "Specific\nBullying",
    }
    final_df = final_df.copy()
    final_df["condition_label"] = final_df["condition"].map(label_map)

    order = ["Baseline", "Single-shot", "Recursive", "Generic\nBullying", "Specific\nBullying"]
    palette = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#27ae60"]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=final_df, x="condition_label", y="ai_score", order=order,
                palette=palette, ax=ax, width=0.5)
    sns.stripplot(data=final_df, x="condition_label", y="ai_score", order=order,
                  color="black", alpha=0.3, size=4, ax=ax, jitter=True)

    ax.set_xlabel("Condition", fontsize=12)
    ax.set_ylabel("AI Detection Score", fontsize=12)
    ax.set_title("Distribution of AI Detection Scores by Condition", fontsize=14, fontweight="bold")
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig("results/plots/score_distributions.png", dpi=150)
    plt.close()
    print("Saved: results/plots/score_distributions.png")


def plot_per_prompt_heatmap(df):
    """Heatmap showing scores per prompt x condition."""
    # Get final scores
    records = []
    for cond in ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            for _, row in cond_df.iterrows():
                records.append({"prompt_id": row["prompt_id"], "condition": cond, "score": row["ai_score"]})
        else:
            max_iter = cond_df["iteration"].max()
            for _, row in cond_df[cond_df["iteration"] == max_iter].iterrows():
                records.append({"prompt_id": row["prompt_id"], "condition": cond, "score": row["ai_score"]})

    pivot_df = pd.DataFrame(records).pivot(index="prompt_id", columns="condition", values="score")
    col_order = ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]
    pivot_df = pivot_df[[c for c in col_order if c in pivot_df.columns]]

    fig, ax = plt.subplots(figsize=(10, max(6, len(pivot_df) * 0.3)))
    sns.heatmap(pivot_df, cmap="RdYlGn_r", vmin=0, vmax=1, annot=True, fmt=".2f",
                ax=ax, cbar_kws={"label": "AI Detection Score"})
    ax.set_title("AI Detection Scores: Per Prompt × Condition", fontsize=13, fontweight="bold")
    ax.set_ylabel("Prompt ID")
    ax.set_xlabel("Condition")

    plt.tight_layout()
    plt.savefig("results/plots/per_prompt_heatmap.png", dpi=150)
    plt.close()
    print("Saved: results/plots/per_prompt_heatmap.png")


def plot_reduction_from_baseline(df):
    """Plot how much each condition reduces detection from baseline."""
    baseline_scores = df[df["condition"] == "baseline"].set_index("prompt_id")["ai_score"]

    conditions = ["single_shot", "recursive", "generic_bully", "specific_bully"]
    labels = ["Single-shot", "Recursive\nparaphrase", "Generic\nbullying", "Specific\nbullying"]
    colors = ["#f39c12", "#3498db", "#2ecc71", "#27ae60"]

    reductions = {}
    for cond in conditions:
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            scores = cond_df.set_index("prompt_id")["ai_score"]
        else:
            max_iter = cond_df["iteration"].max()
            scores = cond_df[cond_df["iteration"] == max_iter].set_index("prompt_id")["ai_score"]

        common = baseline_scores.index.intersection(scores.index)
        reductions[cond] = (baseline_scores[common] - scores[common]).values

    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(len(conditions))
    bplots = ax.boxplot([reductions[c] for c in conditions], positions=positions,
                        patch_artist=True, widths=0.5)
    for patch, color in zip(bplots['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reduction in AI Score (positive = more human)", fontsize=12)
    ax.set_title("Detection Score Reduction from Baseline", fontsize=14, fontweight="bold")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("results/plots/reduction_from_baseline.png", dpi=150)
    plt.close()
    print("Saved: results/plots/reduction_from_baseline.png")


def main():
    df, stats = load_data()
    print(f"Loaded {len(df)} scored entries")

    plot_final_scores_comparison(df, stats)
    plot_iteration_trajectory(df)
    plot_score_distributions(df)
    plot_per_prompt_heatmap(df)
    plot_reduction_from_baseline(df)

    print("\nAll plots saved to results/plots/")


if __name__ == "__main__":
    main()
