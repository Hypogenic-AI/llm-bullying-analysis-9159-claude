# Resources Catalog

## Summary
Resources gathered for studying iterative rejection of LLM outputs ("LLM bullying") as a mechanism for evading AI-generated text detectors. The hypothesis is that iteratively telling an LLM its output "sounds too AI" produces text that passes detectors more effectively than single-prompt instructions.

## Papers
Total papers downloaded: 13

| # | Title | Authors | Year | File | Key Finding |
|---|-------|---------|------|------|-------------|
| 1 | Adversarial Paraphrasing | Cheng et al. | 2025 | papers/cheng_2025_adversarial_paraphrasing.pdf | Detector-guided paraphrasing reduces detection 87.88% avg; simple paraphrasing can *increase* detection |
| 2 | PADBen Benchmark | Zha et al. | 2025 | papers/zha_2025_padbench_paraphrase_attack_benchmark.pdf | Iterative paraphrasing creates "intermediate laundering region" in embedding space |
| 3 | Erosion of LLM Signatures | Shahriar et al. | 2025 | papers/shahriar_2025_erosion_llm_signatures.pdf | 25.4% detection decline over 5 paraphrasing stages |
| 4 | SICO Guided Evasion | Lu et al. | 2023 | papers/lu_2023_sico_guided_evasion.pdf | Optimized prompts beat naive "sound human" instructions |
| 5 | DIPPER Paraphrasing | Krishna et al. | 2023 | papers/krishna_2023_dipper_paraphrasing_evades_detectors.pdf | DIPPER drops DetectGPT from 70.3% to 4.6% |
| 6 | Ship of Theseus | Tripto et al. | 2023 | papers/tripto_2023_ship_of_theseus_paraphrasing.pdf | Successive paraphrasing erodes authorship signatures |
| 7 | Self-Refine | Madaan et al. | 2023 | papers/madaan_2023_self_refine.pdf | Iterative refinement improves ~20% over single-pass |
| 8 | PAIR Jailbreaking | Chao et al. | 2023 | papers/chao_2023_pair_jailbreaking.pdf | Iterative prompt refinement succeeds in <20 queries |
| 9 | RADAR Detection | Hu et al. | 2023 | papers/hu_2023_radar_robust_detection.pdf | Adversarially-trained robust detector baseline |
| 10 | Can AI Text be Detected? | Sadasivan et al. | 2023 | papers/sadasivan_2023_can_ai_text_be_detected.pdf | Theoretical limits on reliable AI text detection |
| 11 | Watermarks in Sand | Zhang et al. | 2023 | papers/zhang_2023_watermarks_in_sand.pdf | Strong watermarking is provably impossible |
| 12 | DetectGPT | Mitchell et al. | 2023 | papers/mitchell_2023_detectgpt.pdf | Zero-shot detection via log-prob curvature |
| 13 | Fast-DetectGPT | Bao et al. | 2024 | papers/bao_2024_fast_detectgpt.pdf | Efficient zero-shot detection baseline |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets downloaded: 2

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| RAID | HuggingFace `liamdugan/raid` | 10M+ docs, 1000 sampled | Detection | datasets/raid_sample/ | 11 LLMs, 12 attack types, MIT license |
| MAGE | HuggingFace `yaful/MAGE` | 437K+, 1000 sampled | Detection | datasets/mage_sample/ | 7 LLM families, Apache 2.0 |

See datasets/README.md for download instructions and data structure details.

## Code Repositories
Total repositories cloned: 4

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| Adversarial Paraphrasing | github.com/chengez/Adversarial-Paraphrasing | Detector-guided attack framework | code/adversarial-paraphrasing/ |
| PADBen Benchmark | github.com/JonathanZha47/PadBen-Paraphrase-Attack-Benchmark | Iterative paraphrase benchmark | code/padben-benchmark/ |
| DIPPER Paraphrases | github.com/martiansideofthemoon/ai-detection-paraphrases | T5-11B paraphraser + eval | code/dipper-paraphrases/ |
| Erosion LLM Signatures | github.com/sadat1971/Erosion_LLM_Signatures | Cascaded paraphrasing eval | code/erosion-llm-signatures/ |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
- Used paper-finder service with diligent mode for "AI text detection evasion LLM humanization iterative prompting"
- Supplemented with targeted web searches on Semantic Scholar and arXiv
- Focused on 2023-2025 papers for state-of-the-art coverage
- Prioritized papers with code availability and established benchmarks

### Selection Criteria
- Direct relevance to iterative rejection / paraphrase attacks on AI detectors
- Papers with quantitative results comparing single-pass vs. iterative approaches
- Availability of code and datasets for reproducibility
- Citation count and venue prestige for foundational works

### Key Insights from Literature

1. **Simple paraphrasing can backfire:** Adversarial Paraphrasing (Cheng et al.) shows that naive single-pass paraphrasing *increases* detection on RADAR (+8.57%) and Fast-DetectGPT (+15.03%). This is the strongest evidence that "just ask it to sound human" is inferior to iterative approaches.

2. **Progressive erosion is well-documented:** Multiple papers (Erosion, PADBen, Ship of Theseus) quantify how detection degrades monotonically with paraphrasing iterations.

3. **An "intermediate laundering region" exists:** PADBen shows that iteratively paraphrased text occupies a distinct region in embedding space — semantically displaced from originals but preserving generation patterns.

4. **Detector-guided feedback is key:** Adversarial Paraphrasing achieves 87.88% detection reduction because it uses detector scores as feedback. This is analogous to human "bullying" where the human acts as a proxy detector.

5. **The gap in the literature:** No paper explicitly studies the conversational "bullying" scenario where a human repeatedly rejects outputs as "too AI-sounding." This is our research opportunity.

## Recommendations for Experiment Design

### Primary Datasets
1. **RAID** — Best for multi-LLM, multi-domain evaluation with built-in attack variants
2. **MAGE** — Good diversity, used as primary dataset in the most relevant paper (Adversarial Paraphrasing)

### Baseline Methods (4 conditions)
1. **Single-prompt instruction:** One-shot "Write this so it doesn't sound like AI"
2. **Simple paraphrase:** "Paraphrase this text" (single pass)
3. **Recursive paraphrase:** Multiple passes of "Paraphrase this" without detection feedback
4. **Iterative rejection ("bullying"):** "This still sounds like AI, here's what gives it away: [feedback]. Try again."

### Detectors to Evaluate Against
- **RADAR** (robust trained detector) — interesting because simple paraphrase makes it *better*
- **Fast-DetectGPT** (efficient zero-shot)
- **OpenAI-RoBERTa-Large** (standard trained classifier)
- **Binoculars** (zero-shot)

### Key Metrics
- Detection score (AI probability) across iterations 0-5+
- T@1%F before and after attack
- Text quality preservation (perplexity, semantic similarity to original)
- Number of iterations needed to reach <50% detection

### Experimental Design
- Sample 200-500 AI texts from RAID/MAGE
- Apply each of the 4 conditions
- For iterative rejection, test with different feedback strategies:
  - Generic: "This sounds like AI, try again"
  - Specific: "The word choices X, Y, Z sound AI-generated"
  - Detector-informed: Include actual detector scores in feedback
- Track detection scores at each iteration
- Measure quality preservation to ensure text remains useful
