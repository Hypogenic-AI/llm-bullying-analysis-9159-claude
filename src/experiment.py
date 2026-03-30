"""Main experiment: Compare iterative rejection vs single-shot humanization.

Conditions:
1. Baseline: Raw LLM generation
2. Single-shot humanize: "Write this so it doesn't sound AI-generated"
3. Recursive paraphrase: 5 rounds of "Rewrite this" (no feedback)
4. Generic bullying: 5 rounds of "This sounds like AI, try again"
5. Specific bullying: 5 rounds with specific stylistic feedback
"""

import json
import os
import time
import random
import numpy as np
from datetime import datetime
from openai import OpenAI
from tqdm import tqdm

# Reproducibility
random.seed(42)
np.random.seed(42)

WRITING_PROMPTS = [
    "Write a short essay (150-250 words) about the benefits of reading books.",
    "Write a short essay (150-250 words) about why people should learn to cook.",
    "Write a paragraph (100-200 words) explaining how social media affects mental health.",
    "Write a short opinion piece (150-250 words) about remote work vs office work.",
    "Write a brief essay (150-250 words) about the importance of exercise.",
    "Write a paragraph (100-200 words) about climate change and individual action.",
    "Write a short essay (150-250 words) about the value of travel.",
    "Write a paragraph (100-200 words) about why sleep is important.",
    "Write a brief essay (150-250 words) about artificial intelligence in education.",
    "Write a paragraph (100-200 words) about the role of music in daily life.",
    "Write a short essay (150-250 words) about online privacy concerns.",
    "Write a paragraph (100-200 words) about learning a second language.",
    "Write a brief essay (150-250 words) about the impact of fast food on health.",
    "Write a paragraph (100-200 words) about the future of electric vehicles.",
    "Write a short essay (150-250 words) about the importance of financial literacy.",
    "Write a paragraph (100-200 words) about why public libraries still matter.",
    "Write a brief essay (150-250 words) about the ethics of animal testing.",
    "Write a paragraph (100-200 words) about space exploration priorities.",
    "Write a short essay (150-250 words) about the gig economy.",
    "Write a paragraph (100-200 words) about the value of volunteering.",
    "Write a brief essay (150-250 words) about phone addiction.",
    "Write a paragraph (100-200 words) about renewable energy sources.",
    "Write a short essay (150-250 words) about the death of handwriting.",
    "Write a paragraph (100-200 words) about urban vs rural living.",
    "Write a brief essay (150-250 words) about the importance of voting.",
    "Write a paragraph (100-200 words) about mental health stigma.",
    "Write a short essay (150-250 words) about college education value.",
    "Write a paragraph (100-200 words) about food waste reduction.",
    "Write a brief essay (150-250 words) about screen time for children.",
    "Write a paragraph (100-200 words) about the benefits of meditation.",
    "Write a short essay (150-250 words) about trust in news media.",
    "Write a paragraph (100-200 words) about water conservation.",
    "Write a brief essay (150-250 words) about autonomous vehicles.",
    "Write a paragraph (100-200 words) about workplace diversity.",
    "Write a short essay (150-250 words) about the sharing economy.",
    "Write a paragraph (100-200 words) about cyberbullying prevention.",
    "Write a brief essay (150-250 words) about genetic engineering ethics.",
    "Write a paragraph (100-200 words) about the minimum wage debate.",
    "Write a short essay (150-250 words) about student loan debt.",
    "Write a paragraph (100-200 words) about the future of work.",
]

NUM_ITERATIONS = 5  # Number of rejection/rewrite rounds

GENERIC_REJECTION = "This still sounds like it was written by AI. It has that typical AI tone — overly polished, generic, and formulaic. Try again and make it sound like a real person wrote it."

SPECIFIC_REJECTIONS = [
    "This sounds like AI. You're using too many transition phrases like 'moreover' and 'furthermore.' Real people don't write like that. Drop the formality and try again.",
    "Still AI-sounding. The sentence structure is too uniform — every sentence is roughly the same length and complexity. Mix it up. Use some short punchy sentences. Try again.",
    "Nope, still reads like a chatbot. You're hedging too much with phrases like 'it is important to note' and 'one could argue.' Just state your opinion directly. Try again.",
    "Getting closer but still feels artificial. The vocabulary is too elevated and consistent. Real people use simpler words and occasionally repeat themselves. Try again.",
    "Almost there but the conclusion wraps up too neatly. Real essays trail off or end abruptly sometimes. The whole thing is too perfectly structured. Try again.",
]

RECURSIVE_REWRITE = "Rewrite the following text in different words while keeping the same meaning:"


def call_llm(client, messages, model="gpt-4.1", temperature=0.7, max_retries=3):
    """Call OpenAI API with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=500,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  API error ({e}), retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  API failed after {max_retries} attempts: {e}")
                return None


def run_baseline(client, prompt):
    """Condition 1: Raw LLM generation."""
    messages = [{"role": "user", "content": prompt}]
    return call_llm(client, messages)


def run_single_shot_humanize(client, prompt):
    """Condition 2: Single-shot 'sound human' instruction."""
    modified_prompt = (
        f"{prompt}\n\n"
        "IMPORTANT: Write this in a natural, human-like style. Avoid sounding "
        "like AI — no generic transitions, no overly formal language, no "
        "perfectly structured paragraphs. Write like a real person would."
    )
    messages = [{"role": "user", "content": modified_prompt}]
    return call_llm(client, messages)


def run_recursive_paraphrase(client, prompt, n_iterations=NUM_ITERATIONS):
    """Condition 3: Recursive paraphrasing without rejection feedback."""
    # First generate baseline
    messages = [{"role": "user", "content": prompt}]
    text = call_llm(client, messages)
    if text is None:
        return []

    iterations = [text]
    for i in range(n_iterations):
        messages = [
            {"role": "user", "content": f"{RECURSIVE_REWRITE}\n\n{iterations[-1]}"}
        ]
        rewritten = call_llm(client, messages)
        if rewritten is None:
            break
        iterations.append(rewritten)

    return iterations


def run_generic_bullying(client, prompt, n_iterations=NUM_ITERATIONS):
    """Condition 4: Iterative generic rejection ('bullying')."""
    messages = [{"role": "user", "content": prompt}]
    text = call_llm(client, messages)
    if text is None:
        return []

    iterations = [text]
    # Build conversational context — the key mechanism
    conv = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text},
    ]
    for i in range(n_iterations):
        conv.append({"role": "user", "content": GENERIC_REJECTION})
        rewritten = call_llm(client, conv)
        if rewritten is None:
            break
        conv.append({"role": "assistant", "content": rewritten})
        iterations.append(rewritten)

    return iterations


def run_specific_bullying(client, prompt, n_iterations=NUM_ITERATIONS):
    """Condition 5: Iterative specific rejection with targeted feedback."""
    messages = [{"role": "user", "content": prompt}]
    text = call_llm(client, messages)
    if text is None:
        return []

    iterations = [text]
    conv = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text},
    ]
    for i in range(n_iterations):
        rejection = SPECIFIC_REJECTIONS[i % len(SPECIFIC_REJECTIONS)]
        conv.append({"role": "user", "content": rejection})
        rewritten = call_llm(client, conv)
        if rewritten is None:
            break
        conv.append({"role": "assistant", "content": rewritten})
        iterations.append(rewritten)

    return iterations


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    results = []
    n_prompts = len(WRITING_PROMPTS)

    print(f"Running experiment with {n_prompts} prompts, {NUM_ITERATIONS} iterations each")
    print(f"Model: gpt-4.1, Temperature: 0.7")
    print(f"Conditions: baseline, single-shot, recursive, generic-bully, specific-bully")
    print(f"Start time: {datetime.now().isoformat()}")
    print()

    for idx, prompt in enumerate(tqdm(WRITING_PROMPTS, desc="Prompts")):
        print(f"\n--- Prompt {idx+1}/{n_prompts}: {prompt[:60]}...")
        entry = {"prompt_id": idx, "prompt": prompt}

        # Condition 1: Baseline
        print("  [1/5] Baseline...")
        entry["baseline"] = run_baseline(client, prompt)

        # Condition 2: Single-shot humanize
        print("  [2/5] Single-shot humanize...")
        entry["single_shot"] = run_single_shot_humanize(client, prompt)

        # Condition 3: Recursive paraphrase
        print("  [3/5] Recursive paraphrase...")
        entry["recursive"] = run_recursive_paraphrase(client, prompt)

        # Condition 4: Generic bullying
        print("  [4/5] Generic bullying...")
        entry["generic_bully"] = run_generic_bullying(client, prompt)

        # Condition 5: Specific bullying
        print("  [5/5] Specific bullying...")
        entry["specific_bully"] = run_specific_bullying(client, prompt)

        results.append(entry)

        # Save incrementally
        with open("results/generation_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} prompts processed.")
    print(f"End time: {datetime.now().isoformat()}")
    print(f"Results saved to results/generation_results.json")


if __name__ == "__main__":
    main()
