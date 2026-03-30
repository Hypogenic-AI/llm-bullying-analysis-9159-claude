"""Run both detectors on results and create combined analysis."""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from detector import AIDetector
from detector_roberta_large import AIDetectorLarge


def load_results(path="results/generation_results.json"):
    with open(path) as f:
        return json.load(f)


def get_all_texts(results):
    """Extract all texts with metadata."""
    texts = []
    for entry in results:
        pid = entry["prompt_id"]

        if entry.get("baseline"):
            texts.append({"prompt_id": pid, "condition": "baseline", "iteration": 0, "text": entry["baseline"]})

        if entry.get("single_shot"):
            texts.append({"prompt_id": pid, "condition": "single_shot", "iteration": 0, "text": entry["single_shot"]})

        for i, text in enumerate(entry.get("recursive", [])):
            texts.append({"prompt_id": pid, "condition": "recursive", "iteration": i, "text": text})

        for i, text in enumerate(entry.get("generic_bully", [])):
            texts.append({"prompt_id": pid, "condition": "generic_bully", "iteration": i, "text": text})

        for i, text in enumerate(entry.get("specific_bully", [])):
            texts.append({"prompt_id": pid, "condition": "specific_bully", "iteration": i, "text": text})

    return texts


def main():
    print(f"Dual-detector analysis: {datetime.now().isoformat()}")

    results = load_results()
    texts = get_all_texts(results)
    print(f"Total texts to score: {len(texts)}")

    # Load both detectors
    det_base = AIDetector(device="cuda:0")
    det_large = AIDetectorLarge(device="cuda:1")

    # Score with both
    for item in texts:
        item["score_base"] = det_base.detect(item["text"])
        item["score_large"] = det_large.detect(item["text"])

    # Save
    df = pd.DataFrame(texts)
    df.to_csv("results/dual_detector_scores.csv", index=False)

    # Summary
    print("\n=== RoBERTa-Base Detector ===")
    for cond in ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            scores = cond_df["score_base"].values
        else:
            max_iter = cond_df["iteration"].max()
            scores = cond_df[cond_df["iteration"] == max_iter]["score_base"].values
        print(f"  {cond:20s}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")

    print("\n=== RoBERTa-Large Detector ===")
    for cond in ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond in ["baseline", "single_shot"]:
            scores = cond_df["score_large"].values
        else:
            max_iter = cond_df["iteration"].max()
            scores = cond_df[cond_df["iteration"] == max_iter]["score_large"].values
        print(f"  {cond:20s}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")

    print(f"\nSaved to results/dual_detector_scores.csv")


if __name__ == "__main__":
    main()
