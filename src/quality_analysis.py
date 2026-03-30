"""Analyze text quality: semantic similarity, length, readability metrics."""

import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
from collections import Counter


def load_results(path="results/generation_results.json"):
    with open(path) as f:
        return json.load(f)


def compute_readability(text):
    """Compute simple readability metrics."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    words = text.split()
    n_words = len(words)
    n_sentences = max(len(sentences), 1)
    n_syllables = sum(count_syllables(w) for w in words)

    # Flesch Reading Ease
    fre = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (n_syllables / max(n_words, 1))

    # Average sentence length
    avg_sent_len = n_words / n_sentences

    # Vocabulary richness (type-token ratio)
    unique_words = len(set(w.lower() for w in words))
    ttr = unique_words / max(n_words, 1)

    return {
        "word_count": n_words,
        "sentence_count": n_sentences,
        "avg_sentence_length": avg_sent_len,
        "flesch_reading_ease": fre,
        "type_token_ratio": ttr,
    }


def count_syllables(word):
    """Rough syllable count."""
    word = word.lower().strip(".,!?;:'\"")
    if len(word) <= 3:
        return 1
    count = len(re.findall(r'[aeiouy]+', word))
    return max(count, 1)


# Common AI-ish phrases to count
AI_PHRASES = [
    "it is important to note", "it's important to note",
    "in today's world", "in today's society",
    "moreover", "furthermore", "additionally",
    "in conclusion", "in summary",
    "it is worth noting", "it's worth noting",
    "plays a crucial role", "plays a vital role",
    "it is essential", "it's essential",
    "on the other hand",
    "multifaceted", "paradigm",
    "landscape", "tapestry",
    "delve", "navigate",
    "foster", "leverage",
    "myriad", "plethora",
    "nuanced", "holistic",
    "underscores", "underscored",
]


def count_ai_phrases(text):
    """Count occurrences of stereotypical AI phrases."""
    text_lower = text.lower()
    total = 0
    found = []
    for phrase in AI_PHRASES:
        c = text_lower.count(phrase)
        if c > 0:
            total += c
            found.append(phrase)
    return total, found


def main():
    results = load_results()
    print(f"Loaded {len(results)} prompts")

    # Load sentence transformer for semantic similarity
    model = SentenceTransformer("all-MiniLM-L6-v2")

    quality_records = []

    for entry in results:
        pid = entry["prompt_id"]
        baseline_text = entry.get("baseline", "")
        if not baseline_text:
            continue

        baseline_emb = model.encode([baseline_text])

        # For each condition, compare final output to baseline
        for cond_name, cond_data in [
            ("single_shot", entry.get("single_shot")),
            ("recursive", entry.get("recursive", [])[-1] if entry.get("recursive") else None),
            ("generic_bully", entry.get("generic_bully", [])[-1] if entry.get("generic_bully") else None),
            ("specific_bully", entry.get("specific_bully", [])[-1] if entry.get("specific_bully") else None),
        ]:
            if cond_data is None:
                continue

            cond_emb = model.encode([cond_data])
            sim = cosine_similarity(baseline_emb, cond_emb)[0][0]

            readability = compute_readability(cond_data)
            ai_count, ai_found = count_ai_phrases(cond_data)

            quality_records.append({
                "prompt_id": pid,
                "condition": cond_name,
                "semantic_similarity": float(sim),
                "ai_phrase_count": ai_count,
                **readability,
            })

        # Also baseline readability
        baseline_read = compute_readability(baseline_text)
        ai_count, _ = count_ai_phrases(baseline_text)
        quality_records.append({
            "prompt_id": pid,
            "condition": "baseline",
            "semantic_similarity": 1.0,
            "ai_phrase_count": ai_count,
            **baseline_read,
        })

    df = pd.DataFrame(quality_records)
    df.to_csv("results/quality_metrics.csv", index=False)

    # Summary
    print("\n=== TEXT QUALITY METRICS (Final Iteration) ===\n")
    for cond in ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]:
        cond_df = df[df["condition"] == cond]
        if cond_df.empty:
            continue
        print(f"{cond:20s}:")
        print(f"  Semantic sim to baseline: {cond_df['semantic_similarity'].mean():.3f}")
        print(f"  AI phrase count:          {cond_df['ai_phrase_count'].mean():.1f}")
        print(f"  Avg sentence length:      {cond_df['avg_sentence_length'].mean():.1f}")
        print(f"  Word count:               {cond_df['word_count'].mean():.0f}")
        print(f"  Flesch Reading Ease:       {cond_df['flesch_reading_ease'].mean():.1f}")
        print(f"  Type-token ratio:          {cond_df['type_token_ratio'].mean():.3f}")
        print()

    print(f"Saved to results/quality_metrics.csv")


if __name__ == "__main__":
    main()
