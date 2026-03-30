"""Analyze experiment results: run AI detector on all generated texts and compute statistics."""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))
from detector import AIDetector


def load_results(path="results/generation_results.json"):
    with open(path) as f:
        return json.load(f)


def score_all_texts(results, detector):
    """Run detector on all texts from all conditions."""
    scored = []

    for entry in results:
        pid = entry["prompt_id"]

        # Baseline
        if entry.get("baseline"):
            score = detector.detect(entry["baseline"])
            scored.append({
                "prompt_id": pid, "condition": "baseline",
                "iteration": 0, "text": entry["baseline"], "ai_score": score
            })

        # Single-shot
        if entry.get("single_shot"):
            score = detector.detect(entry["single_shot"])
            scored.append({
                "prompt_id": pid, "condition": "single_shot",
                "iteration": 0, "text": entry["single_shot"], "ai_score": score
            })

        # Recursive paraphrase (list of iterations)
        for i, text in enumerate(entry.get("recursive", [])):
            score = detector.detect(text)
            scored.append({
                "prompt_id": pid, "condition": "recursive",
                "iteration": i, "text": text, "ai_score": score
            })

        # Generic bullying
        for i, text in enumerate(entry.get("generic_bully", [])):
            score = detector.detect(text)
            scored.append({
                "prompt_id": pid, "condition": "generic_bully",
                "iteration": i, "text": text, "ai_score": score
            })

        # Specific bullying
        for i, text in enumerate(entry.get("specific_bully", [])):
            score = detector.detect(text)
            scored.append({
                "prompt_id": pid, "condition": "specific_bully",
                "iteration": i, "text": text, "ai_score": score
            })

    return scored


def compute_statistics(df):
    """Compute descriptive and inferential statistics."""
    stats_output = {}

    # Per-condition final scores (iteration 0 for baseline/single_shot, max iteration for others)
    final_scores = {}
    for cond in df["condition"].unique():
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            final_scores[cond] = cond_df["ai_score"].values
        else:
            max_iter = cond_df["iteration"].max()
            final_scores[cond] = cond_df[cond_df["iteration"] == max_iter]["ai_score"].values

    # Descriptive stats
    print("\n=== DESCRIPTIVE STATISTICS (Final Iteration Scores) ===\n")
    desc_stats = {}
    for cond, scores in final_scores.items():
        desc_stats[cond] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "median": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "n": len(scores),
            "pct_below_50": float(np.mean(scores < 0.5) * 100),
        }
        print(f"{cond:20s}: mean={np.mean(scores):.3f} ± {np.std(scores):.3f}, "
              f"median={np.median(scores):.3f}, <0.5: {np.mean(scores < 0.5)*100:.1f}%")

    stats_output["descriptive"] = desc_stats

    # Pairwise comparisons with baseline
    print("\n=== HYPOTHESIS TESTS (vs Baseline) ===\n")
    comparisons = {}
    baseline_scores = final_scores.get("baseline", np.array([]))

    for cond in ["single_shot", "recursive", "generic_bully", "specific_bully"]:
        if cond not in final_scores or len(baseline_scores) == 0:
            continue
        cond_scores = final_scores[cond]
        # Use minimum length for paired test
        n = min(len(baseline_scores), len(cond_scores))
        if n < 3:
            continue

        b = baseline_scores[:n]
        c = cond_scores[:n]

        # Wilcoxon signed-rank test (non-parametric paired test)
        try:
            stat_w, p_w = stats.wilcoxon(b, c, alternative="greater")
        except Exception:
            stat_w, p_w = np.nan, np.nan

        # Paired t-test
        stat_t, p_t = stats.ttest_rel(b, c)

        # Effect size (Cohen's d for paired samples)
        diff = b - c
        d = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0

        comparisons[cond] = {
            "mean_reduction": float(np.mean(b) - np.mean(c)),
            "wilcoxon_stat": float(stat_w) if not np.isnan(stat_w) else None,
            "wilcoxon_p": float(p_w) if not np.isnan(p_w) else None,
            "ttest_stat": float(stat_t),
            "ttest_p": float(p_t),
            "cohens_d": float(d),
            "n_pairs": int(n),
        }

        sig_w = "***" if p_w < 0.001 else "**" if p_w < 0.01 else "*" if p_w < 0.05 else "ns"
        print(f"Baseline vs {cond:20s}: Δ={np.mean(b)-np.mean(c):+.3f}, "
              f"d={d:.2f}, Wilcoxon p={p_w:.4f} {sig_w}")

    stats_output["comparisons_vs_baseline"] = comparisons

    # Pairwise: bullying vs single-shot
    print("\n=== KEY COMPARISON: Bullying vs Single-Shot ===\n")
    key_comparisons = {}
    if "single_shot" in final_scores:
        ss = final_scores["single_shot"]
        for cond in ["generic_bully", "specific_bully"]:
            if cond not in final_scores:
                continue
            cs = final_scores[cond]
            n = min(len(ss), len(cs))
            if n < 3:
                continue
            s, c_ = ss[:n], cs[:n]
            try:
                stat_w, p_w = stats.wilcoxon(s, c_, alternative="greater")
            except Exception:
                stat_w, p_w = np.nan, np.nan
            diff = s - c_
            d = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0
            key_comparisons[f"single_shot_vs_{cond}"] = {
                "mean_reduction": float(np.mean(s) - np.mean(c_)),
                "wilcoxon_p": float(p_w) if not np.isnan(p_w) else None,
                "cohens_d": float(d),
            }
            sig_w = "***" if p_w < 0.001 else "**" if p_w < 0.01 else "*" if p_w < 0.05 else "ns"
            print(f"Single-shot vs {cond:20s}: Δ={np.mean(s)-np.mean(c_):+.3f}, "
                  f"d={d:.2f}, p={p_w:.4f} {sig_w}")

    stats_output["key_comparisons"] = key_comparisons

    # Iteration-level analysis for iterative conditions
    print("\n=== ITERATION TRAJECTORY ===\n")
    iteration_stats = {}
    for cond in ["recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond_df.empty:
            continue
        iter_means = cond_df.groupby("iteration")["ai_score"].agg(["mean", "std", "count"])
        iteration_stats[cond] = {
            int(k): {"mean": float(v["mean"]), "std": float(v["std"]), "n": int(v["count"])}
            for k, v in iter_means.iterrows()
        }
        print(f"{cond}:")
        for it, row in iter_means.iterrows():
            print(f"  Iter {it}: {row['mean']:.3f} ± {row['std']:.3f} (n={int(row['count'])})")

    stats_output["iteration_trajectory"] = iteration_stats

    return stats_output


def main():
    print(f"Analysis started: {datetime.now().isoformat()}")

    # Load results
    results = load_results()
    print(f"Loaded {len(results)} prompts")

    # Initialize detector
    detector = AIDetector()

    # Score all texts
    print("\nScoring all texts with AI detector...")
    scored = score_all_texts(results, detector)
    print(f"Scored {len(scored)} texts total")

    # Save scored data
    with open("results/scored_results.json", "w") as f:
        json.dump(scored, f, indent=2)

    # Create DataFrame
    df = pd.DataFrame(scored)
    df.to_csv("results/scored_results.csv", index=False)

    # Compute statistics
    stats_output = compute_statistics(df)

    # Save statistics
    with open("results/statistics.json", "w") as f:
        json.dump(stats_output, f, indent=2)

    print(f"\nResults saved to results/scored_results.csv and results/statistics.json")
    print(f"Analysis completed: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
