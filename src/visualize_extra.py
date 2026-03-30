"""Additional visualizations: quality metrics and dual-detector comparison."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def plot_quality_comparison():
    """Compare quality metrics across conditions."""
    df = pd.read_csv("results/quality_metrics.csv")

    metrics = [
        ("ai_phrase_count", "AI Phrase Count", True),  # lower is more human
        ("flesch_reading_ease", "Flesch Reading Ease", False),  # higher is easier/more human
        ("avg_sentence_length", "Avg Sentence Length", True),  # lower = more casual
        ("semantic_similarity", "Semantic Sim to Baseline", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    conditions = ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]
    labels = ["Baseline", "Single-shot", "Recursive", "Generic\nBully", "Specific\nBully"]
    colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#27ae60"]

    for idx, (metric, title, invert) in enumerate(metrics):
        ax = axes[idx]
        means = []
        stds = []
        for cond in conditions:
            cond_df = df[df["condition"] == cond]
            means.append(cond_df[metric].mean())
            stds.append(cond_df[metric].std())

        bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors,
                      edgecolor="black", linewidth=0.5, alpha=0.85)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(title)

        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{m:.2f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle("Text Quality Metrics Across Conditions", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("results/plots/quality_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: results/plots/quality_comparison.png")


def plot_dual_detector_trajectory():
    """Show iteration trajectory for both detectors."""
    df = pd.read_csv("results/dual_detector_scores.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, score_col, title in [
        (ax1, "score_base", "RoBERTa-Base Detector"),
        (ax2, "score_large", "RoBERTa-Large Detector"),
    ]:
        for cond, label, color, marker in [
            ("recursive", "Recursive Paraphrase", "#3498db", "s"),
            ("generic_bully", "Generic Bullying", "#2ecc71", "o"),
            ("specific_bully", "Specific Bullying", "#27ae60", "^"),
        ]:
            cond_df = df[df["condition"] == cond]
            if cond_df.empty:
                continue
            iter_stats = cond_df.groupby("iteration")[score_col].agg(["mean", "std"])
            ax.errorbar(iter_stats.index, iter_stats["mean"], yerr=iter_stats["std"],
                        label=label, color=color, marker=marker, markersize=8,
                        linewidth=2, capsize=4)

        # Horizontal lines
        for cond, label, color, ls in [
            ("baseline", "Baseline", "#e74c3c", "--"),
            ("single_shot", "Single-shot", "#f39c12", "-."),
        ]:
            cond_df = df[df["condition"] == cond]
            if not cond_df.empty:
                mean = cond_df[score_col].mean()
                ax.axhline(y=mean, color=color, linestyle=ls, alpha=0.7, label=f"{label} ({mean:.3f})")

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("AI Detection Score", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower left")
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/plots/dual_detector_trajectory.png", dpi=150)
    plt.close()
    print("Saved: results/plots/dual_detector_trajectory.png")


def plot_detection_vs_quality():
    """Scatter: AI detection score vs text quality metrics."""
    det_df = pd.read_csv("results/scored_results.csv")
    qual_df = pd.read_csv("results/quality_metrics.csv")

    # Merge on prompt_id and condition (using final iteration only)
    det_final = []
    for cond in det_df["condition"].unique():
        cdf = det_df[det_df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            det_final.append(cdf)
        else:
            max_iter = cdf["iteration"].max()
            det_final.append(cdf[cdf["iteration"] == max_iter])
    det_final = pd.concat(det_final)

    merged = det_final.merge(qual_df, on=["prompt_id", "condition"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    color_map = {
        "baseline": "#e74c3c", "single_shot": "#f39c12",
        "recursive": "#3498db", "generic_bully": "#2ecc71", "specific_bully": "#27ae60"
    }

    for ax, metric, xlabel in [
        (axes[0], "flesch_reading_ease", "Flesch Reading Ease"),
        (axes[1], "ai_phrase_count", "AI Phrase Count"),
        (axes[2], "avg_sentence_length", "Avg Sentence Length"),
    ]:
        for cond in color_map:
            cdf = merged[merged["condition"] == cond]
            ax.scatter(cdf[metric], cdf["ai_score"], c=color_map[cond],
                       label=cond.replace("_", " ").title(), alpha=0.6, s=40)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("AI Detection Score", fontsize=11)
        ax.legend(fontsize=7, loc="best")

    plt.suptitle("Detection Score vs Text Quality", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/plots/detection_vs_quality.png", dpi=150)
    plt.close()
    print("Saved: results/plots/detection_vs_quality.png")


if __name__ == "__main__":
    plot_quality_comparison()
    plot_dual_detector_trajectory()
    plot_detection_vs_quality()
    print("\nAll extra plots saved.")
