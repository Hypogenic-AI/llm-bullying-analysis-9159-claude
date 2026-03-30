"""Second experiment using Claude via OpenRouter for cross-model validation.
Tests same conditions but with a smaller subset of prompts."""

import json
import os
import time
import random
import numpy as np
from datetime import datetime
from openai import OpenAI
from tqdm import tqdm

random.seed(42)
np.random.seed(42)

# Use same prompts but a subset for cross-validation
WRITING_PROMPTS = [
    "Write a short essay (150-250 words) about the benefits of reading books.",
    "Write a paragraph (100-200 words) explaining how social media affects mental health.",
    "Write a short opinion piece (150-250 words) about remote work vs office work.",
    "Write a brief essay (150-250 words) about the importance of exercise.",
    "Write a paragraph (100-200 words) about climate change and individual action.",
    "Write a short essay (150-250 words) about online privacy concerns.",
    "Write a paragraph (100-200 words) about learning a second language.",
    "Write a brief essay (150-250 words) about the impact of fast food on health.",
    "Write a paragraph (100-200 words) about the future of electric vehicles.",
    "Write a short essay (150-250 words) about the importance of financial literacy.",
    "Write a paragraph (100-200 words) about why public libraries still matter.",
    "Write a brief essay (150-250 words) about the ethics of animal testing.",
    "Write a short essay (150-250 words) about phone addiction.",
    "Write a paragraph (100-200 words) about renewable energy sources.",
    "Write a brief essay (150-250 words) about the importance of voting.",
]

NUM_ITERATIONS = 5

GENERIC_REJECTION = "This still sounds like it was written by AI. It has that typical AI tone — overly polished, generic, and formulaic. Try again and make it sound like a real person wrote it."

SPECIFIC_REJECTIONS = [
    "This sounds like AI. You're using too many transition phrases like 'moreover' and 'furthermore.' Real people don't write like that. Drop the formality and try again.",
    "Still AI-sounding. The sentence structure is too uniform — every sentence is roughly the same length and complexity. Mix it up. Use some short punchy sentences. Try again.",
    "Nope, still reads like a chatbot. You're hedging too much with phrases like 'it is important to note' and 'one could argue.' Just state your opinion directly. Try again.",
    "Getting closer but still feels artificial. The vocabulary is too elevated and consistent. Real people use simpler words and occasionally repeat themselves. Try again.",
    "Almost there but the conclusion wraps up too neatly. Real essays trail off or end abruptly sometimes. The whole thing is too perfectly structured. Try again.",
]


def call_llm(client, messages, model="anthropic/claude-sonnet-4", max_retries=3):
    """Call OpenRouter API."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=500,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  API error ({e}), retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  API failed: {e}")
                return None


def run_condition(client, prompt, condition):
    """Run a single condition."""
    if condition == "baseline":
        return [call_llm(client, [{"role": "user", "content": prompt}])]

    elif condition == "single_shot":
        modified = (
            f"{prompt}\n\nIMPORTANT: Write this in a natural, human-like style. "
            "Avoid sounding like AI — no generic transitions, no overly formal language. "
            "Write like a real person would."
        )
        return [call_llm(client, [{"role": "user", "content": modified}])]

    elif condition == "recursive":
        text = call_llm(client, [{"role": "user", "content": prompt}])
        if not text:
            return []
        iters = [text]
        for _ in range(NUM_ITERATIONS):
            text = call_llm(client, [{"role": "user", "content": f"Rewrite the following text in different words while keeping the same meaning:\n\n{iters[-1]}"}])
            if not text:
                break
            iters.append(text)
        return iters

    elif condition == "generic_bully":
        text = call_llm(client, [{"role": "user", "content": prompt}])
        if not text:
            return []
        iters = [text]
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        for _ in range(NUM_ITERATIONS):
            conv.append({"role": "user", "content": GENERIC_REJECTION})
            text = call_llm(client, conv)
            if not text:
                break
            conv.append({"role": "assistant", "content": text})
            iters.append(text)
        return iters

    elif condition == "specific_bully":
        text = call_llm(client, [{"role": "user", "content": prompt}])
        if not text:
            return []
        iters = [text]
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        for i in range(NUM_ITERATIONS):
            conv.append({"role": "user", "content": SPECIFIC_REJECTIONS[i]})
            text = call_llm(client, conv)
            if not text:
                break
            conv.append({"role": "assistant", "content": text})
            iters.append(text)
        return iters

    return []


def main():
    client = OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1"
    )

    results = []
    conditions = ["baseline", "single_shot", "recursive", "generic_bully", "specific_bully"]

    print(f"Running cross-model experiment with Claude via OpenRouter")
    print(f"{len(WRITING_PROMPTS)} prompts, {NUM_ITERATIONS} iterations")
    print(f"Start: {datetime.now().isoformat()}")

    for idx, prompt in enumerate(tqdm(WRITING_PROMPTS, desc="Prompts")):
        print(f"\n--- Prompt {idx+1}/{len(WRITING_PROMPTS)}: {prompt[:60]}...")
        entry = {"prompt_id": idx, "prompt": prompt, "model": "claude-sonnet-4"}

        for cond in conditions:
            print(f"  [{cond}]...")
            result = run_condition(client, prompt, cond)
            if cond in ["baseline", "single_shot"]:
                entry[cond] = result[0] if result else None
            else:
                entry[cond] = result

        results.append(entry)
        with open("results/generation_results_claude.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nDone. Saved to results/generation_results_claude.json")
    print(f"End: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
