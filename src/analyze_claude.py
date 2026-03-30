"""Analyze Claude experiment results."""

import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from detector import AIDetector


def main():
    with open("results/generation_results_claude.json") as f:
        results = json.load(f)
    print(f"Loaded {len(results)} Claude prompts")

    detector = AIDetector()

    scored = []
    for entry in results:
        pid = entry["prompt_id"]

        if entry.get("baseline"):
            score = detector.detect(entry["baseline"])
            scored.append({"prompt_id": pid, "condition": "baseline", "iteration": 0, "ai_score": score})

        if entry.get("single_shot"):
            score = detector.detect(entry["single_shot"])
            scored.append({"prompt_id": pid, "condition": "single_shot", "iteration": 0, "ai_score": score})

        for i, text in enumerate(entry.get("recursive", [])):
            score = detector.detect(text)
            scored.append({"prompt_id": pid, "condition": "recursive", "iteration": i, "ai_score": score})

        for i, text in enumerate(entry.get("generic_bully", [])):
            score = detector.detect(text)
            scored.append({"prompt_id": pid, "condition": "generic_bully", "iteration": i, "ai_score": score})

        for i, text in enumerate(entry.get("specific_bully", [])):
            score = detector.detect(text)
            scored.append({"prompt_id": pid, "condition": "specific_bully", "iteration": i, "ai_score": score})

    df = pd.DataFrame(scored)
    df.to_csv("results/scored_results_claude.csv", index=False)

    # Summary
    print("\n=== CLAUDE (Sonnet 4) - DESCRIPTIVE STATS (Final Iteration) ===\n")
    for cond in ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            scores = cond_df["ai_score"].values
        else:
            max_iter = cond_df["iteration"].max()
            scores = cond_df[cond_df["iteration"] == max_iter]["ai_score"].values
        print(f"  {cond:20s}: {np.mean(scores):.3f} ± {np.std(scores):.3f}, <0.5: {np.mean(scores<0.5)*100:.1f}%")

    print("\n=== ITERATION TRAJECTORY ===\n")
    for cond in ["recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond_df.empty:
            continue
        iter_stats = cond_df.groupby("iteration")["ai_score"].agg(["mean", "std"])
        print(f"{cond}:")
        for it, row in iter_stats.iterrows():
            print(f"  Iter {it}: {row['mean']:.3f} ± {row['std']:.3f}")

    # Best iteration analysis
    print("\n=== BEST ITERATION ANALYSIS ===\n")
    for cond in ['generic_bully', 'specific_bully']:
        cdf = df[df['condition'] == cond]
        if cdf.empty:
            continue
        best_per = cdf.loc[cdf.groupby('prompt_id')['ai_score'].idxmin()]
        print(f'{cond}:')
        print(f'  Best iter distribution: {dict(best_per["iteration"].value_counts().sort_index())}')
        print(f'  Mean best score: {best_per["ai_score"].mean():.3f}')
        print(f'  % below 0.5 at best: {(best_per["ai_score"] < 0.5).mean()*100:.1f}%')

    print(f"\nSaved to results/scored_results_claude.csv")


if __name__ == "__main__":
    main()
