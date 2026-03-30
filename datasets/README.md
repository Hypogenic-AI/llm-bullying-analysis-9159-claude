# Downloaded Datasets

Data files are NOT committed to git due to size. Follow download instructions below.

## Dataset 1: RAID

### Overview
- **Source:** https://huggingface.co/datasets/liamdugan/raid
- **Size:** 10M+ documents (1000 samples downloaded locally)
- **Format:** HuggingFace Dataset (JSON samples saved)
- **Task:** AI-generated text detection
- **Models:** 11 LLMs including human, llama-chat, GPT-3.5/4, etc.
- **Domains:** abstracts, books, news, recipes, reviews, wiki, etc.
- **Attack types:** 12 types including paraphrasing, homoglyph, whitespace, etc.
- **License:** MIT

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
ds = load_dataset("liamdugan/raid", split="train", streaming=True)
# Or download fully:
ds = load_dataset("liamdugan/raid")
```

**Sample already available:** `raid_sample/train_sample_1000.json`

### Data Structure
```json
{
  "id": "uuid",
  "model": "human|llama-chat|gpt-3.5|...",
  "decoding": "greedy|sampling|null",
  "attack": "none|paraphrase|...",
  "domain": "abstracts|books|news|...",
  "title": "...",
  "prompt": "...",
  "generation": "the actual text..."
}
```

### Notes
- Human texts have `model: "human"` and `attack: "none"`
- AI texts have specific model names and may have attack types applied
- The `extra` split contains additional attack variants
- Ideal for testing iterative rejection across multiple LLM sources

---

## Dataset 2: MAGE

### Overview
- **Source:** https://huggingface.co/datasets/yaful/MAGE
- **Size:** 437K+ samples (1000 samples downloaded locally)
- **Format:** HuggingFace Dataset (JSON samples saved)
- **Task:** AI-generated text detection (binary classification)
- **Models:** 7 LLM families
- **License:** Apache 2.0

### Download Instructions

**Using HuggingFace:**
```python
from datasets import load_dataset
ds = load_dataset("yaful/MAGE", split="train", streaming=True)
# Save samples:
samples = [item for i, item in enumerate(ds) if i < N]
```

**Sample already available:** `mage_sample/train_sample_1000.json`

### Data Structure
```json
{
  "text": "the actual text content...",
  "label": 0 or 1,
  "src": "source identifier"
}
```

### Notes
- `label=0` for human-written, `label=1` for AI-generated
- Used as primary dataset in Adversarial Paraphrasing paper
- Rich diversity of text sources and domains
- Good for sampling AI texts to apply iterative rejection experiments

---

## Recommended Experimental Pipeline

1. **Sample base texts** from RAID (human + AI across multiple LLMs)
2. **Apply iterative "bullying" rejection** to AI texts:
   - Round 0: Original AI text
   - Round 1: "This sounds like AI, rewrite it"
   - Round 2: "Still sounds AI-generated, try again"
   - ...up to Round N
3. **Compare against baselines:**
   - Single-prompt: "Write this so it doesn't sound like AI"
   - Simple paraphrase: "Paraphrase this text"
   - Recursive paraphrase: Multiple paraphrase passes without feedback
4. **Evaluate** each round against multiple detectors (RADAR, Fast-DetectGPT, etc.)
5. **Measure** detection score decay across iterations
