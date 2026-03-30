# Literature Review: LLM Bullying — Iterative Rejection for AI Detection Evasion

## Research Area Overview

This review covers literature on AI-generated text detection, evasion attacks (particularly paraphrase-based), and iterative LLM refinement strategies. The core hypothesis is that iteratively rejecting LLM outputs as "too AI-sounding" leads to text that evades AI detectors more effectively than single-prompt instructions like "write more naturally." The literature strongly supports this, with multiple papers demonstrating that iterative/guided revision dramatically outperforms single-pass approaches.

## Key Papers

### 1. Adversarial Paraphrasing: A Universal Attack for Humanizing AI-Generated Text
- **Authors:** Cheng, Sadasivan, Saberi, Saha, Feizi (UMD)
- **Year:** 2025 (NeurIPS 2025)
- **arXiv:** 2506.07001
- **Key Contribution:** Training-free framework that paraphrases AI text under detector guidance, selecting tokens with lowest "AI score" at each auto-regressive step.
- **Methodology:** At each token generation step during paraphrasing, top-k candidates are scored by an AI detector; the token yielding the lowest AI score is selected. Uses LLaMA-3-8B-Instruct as paraphraser with custom system prompt.
- **Datasets:** MAGE (2000 AI + 2000 human texts, 100-500 tokens each)
- **Key Results:** Simple paraphrasing *increases* detection on RADAR (+8.57%) and Fast-DetectGPT (+15.03%). Adversarial paraphrasing *reduces* detection by 64.49% (RADAR) and 98.96% (Fast-DetectGPT). Average T@1%F reduction of 87.88% across 8 detectors. Text quality maintained (GPT-4o ratings of 5/5).
- **Code:** https://github.com/chengez/Adversarial-Paraphrasing
- **Relevance:** **Critical.** Directly demonstrates that detector-guided iterative token selection (analogous to iterative rejection) massively outperforms naive single-pass paraphrasing. The finding that simple paraphrasing can *increase* detection is particularly important — it shows that naive "rewrite this" instructions can backfire.

### 2. PADBen: Evaluating AI Text Detectors Against Paraphrase Attacks
- **Authors:** Zha, Min, Shanu (Northeastern University)
- **Year:** 2025
- **arXiv:** 2511.00416
- **Key Contribution:** First benchmark for systematic evaluation of detector robustness against iterative paraphrase attacks. Introduces "intermediate laundering region" concept.
- **Methodology:** Five-type text taxonomy (human original, LLM-generated, human-paraphrased, LLM-paraphrased, iteratively LLM-paraphrased). Dual representation space analysis using BGE-M3 embeddings and model hidden states. Five progressive detection tasks.
- **Datasets:** MRPC, HLPC, PAWS combined (16,233 texts); generated Types 2,4,5 using Gemini-2.5-Pro and LLaMA-3-8B
- **Key Results:** Detectors achieve >90% on direct LLM outputs but fail against iteratively-paraphrased content. LLM-paraphrased texts are 3.15× closer to human originals than to LLM-generated texts in embedding space. Iterative paraphrasing induces semantic shifts while *preserving* generation patterns — creating a "laundering region."
- **Code:** https://github.com/JonathanZha47/PadBen-Paraphrase-Attack-Benchmark
- **Relevance:** **Critical.** Provides mechanistic explanation for *why* iterative paraphrasing works: it creates semantic displacement while preserving surface generation patterns, entering a detection blind spot. The five-task benchmark structure is directly useful for experiment design.

### 3. The Erosion of LLM Signatures After Iterative Paraphrasing
- **Authors:** Shahriar, Ayoobi, Mukherjee (U. Houston)
- **Year:** 2025
- **arXiv:** 2512.05311
- **Key Contribution:** Quantifies progressive erosion of LLM-detectable signatures through cascaded paraphrasing stages on scientific ideas.
- **Methodology:** 846 papers from ACL/EMNLP/ICLR/ICML/NeurIPS. Extract research problems, generate ideas with 6 LLMs (GPT-4o, Claude-3.5-Sonnet, etc.). Five-stage cascaded paraphrasing with 4 strategies (general, simplified, brief, technical). Evaluate with BERT, RoBERTa, BigBird, T5, and embedding models.
- **Datasets:** 28,764 paraphrased versions of scientific ideas from 846 papers
- **Key Results:** Detection F1 declines by 25.4% average over 5 paraphrasing stages. BigBird achieves 92.3% F1 at Stage 1 but drops to 63.2% by Stage 5. Fisher's Discriminant Ratio steadily declines across stages. Word Mover's Distance also progressively decreases. Simplified non-expert paraphrasing contributes most to erosion.
- **Code:** https://github.com/sadat1971/Erosion_LLM_Signatures
- **Relevance:** **High.** Directly quantifies the progressive nature of iterative approaches. The finding that simplified style contributes most to erosion suggests specific feedback types are more effective than others.

### 4. Paraphrasing Evades Detectors (DIPPER)
- **Authors:** Krishna, Song, Karpinska, Wieting, Iyyer
- **Year:** 2023 (NeurIPS 2023)
- **arXiv:** 2303.13408
- **Key Contribution:** DIPPER, an 11B parameter T5-based paraphrase model with controllable diversity. Proposed retrieval-based defense.
- **Methodology:** Trained paraphraser with lexical diversity and order diversity controls (0-100). Evaluated against DetectGPT, watermarking, GPTZero, OpenAI classifier.
- **Key Results:** Drops DetectGPT from 70.3% to 4.6% at 1% FPR. Single-pass paraphrasing with high diversity settings is already quite effective.
- **Code:** https://github.com/martiansideofthemoon/ai-detection-paraphrases
- **Relevance:** **High.** Foundational work establishing paraphrase attacks. DIPPER model available on HuggingFace for generating paraphrased variants at controllable diversity levels.

### 5. Self-Refine: Iterative Refinement with Self-Feedback
- **Authors:** Madaan, Tandon, Gupta, et al.
- **Year:** 2023
- **arXiv:** 2303.17651
- **Key Contribution:** Framework where LLM generates output, provides self-feedback, then refines iteratively. ~20% improvement on average across 7 tasks.
- **Relevance:** **Moderate-High.** Establishes the general principle that iterative self-correction produces better outputs than single-pass. Core mechanism underlying the hypothesis.

### 6. SICO: Guided LLM Evasion of AI-Text Detection
- **Authors:** Lu, Liu, He, Tang
- **Year:** 2023
- **arXiv:** 2305.10847
- **Key Contribution:** Substitution-based In-Context example Optimization for constructing evasion prompts automatically.
- **Key Results:** Requires only 40 human examples. Decreases AUC by 0.5 average across 6 detectors. Text maintains human-level readability.
- **Relevance:** **Moderate.** Shows optimized prompting (iteratively constructed) beats naive instructions.

### 7. PAIR: Jailbreaking Black Box LLMs in Twenty Queries
- **Authors:** Chao, Robey, Dobriban, Hassani, Pappas, Wong
- **Year:** 2023
- **arXiv:** 2310.08419
- **Key Contribution:** Iterative prompt refinement for jailbreaking. Attacker LLM refines candidate attacks based on target responses.
- **Relevance:** **Moderate.** Demonstrates the same "bullying" principle: iterative refinement with feedback is orders of magnitude more effective than single-shot approaches.

### 8. RADAR: Robust AI-Text Detection via Adversarial Learning
- **Authors:** Hu, Chen, Ho
- **Year:** 2023
- **arXiv:** 2307.02599
- **Key Contribution:** Joint training of paraphraser and detector via adversarial learning. More robust detector.
- **Relevance:** **Moderate.** Important baseline detector; shows the arms race dynamic.

### 9. Can AI-Generated Text be Reliably Detected?
- **Authors:** Sadasivan, Kumar, Balasubramanian, Wang, Feizi
- **Year:** 2023
- **arXiv:** 2303.11156
- **Key Contribution:** Theoretical analysis of detection limits. Recursive paraphrasing stress-tests detectors.
- **Relevance:** **Moderate.** Provides theoretical grounding that detection is fundamentally limited.

### 10. DetectGPT / Fast-DetectGPT
- **Authors:** Mitchell et al. (2023) / Bao et al. (2024)
- **arXiv:** 2301.11305 / 2310.05130
- **Key Contribution:** Zero-shot detection via log-probability curvature. Fast-DetectGPT improves efficiency.
- **Relevance:** **Baseline detectors.** Key targets for evasion experiments.

### 11. Ship of Theseus: Paraphrasing in LLM-Generated Texts
- **Authors:** Tripto et al.
- **Year:** 2023 (ACL 2024)
- **arXiv:** 2311.08374
- **Key Contribution:** Studies how successive paraphrasing iterations change authorship attribution.
- **Relevance:** **Moderate.** Shows iterative paraphrasing progressively erodes detectable authorial signatures.

### 12. Watermarks in the Sand: Impossibility of Strong Watermarking
- **Authors:** Zhang, Edelman, Francati, et al.
- **Year:** 2023
- **arXiv:** 2311.04378
- **Key Contribution:** Proves strong watermarking is impossible under natural assumptions.
- **Relevance:** **Background.** Theoretical support that iterative approaches will eventually defeat any detection.

## Common Methodologies

1. **Paraphrase-based attacks:** Use LLMs to rewrite AI text while preserving meaning. Simple (single-pass), recursive (multiple passes), and adversarial (detector-guided) variants.
2. **Detector-guided generation:** Token-level or sentence-level selection guided by detector scores (Adversarial Paraphrasing, TempParaphraser).
3. **Iterative self-refinement:** LLM generates, evaluates, and revises its own output (Self-Refine, PAIR).
4. **Embedding space analysis:** Track how text representations shift through paraphrasing iterations (PADBen, Erosion).

## Standard Baselines

- **Detectors:** OpenAI-RoBERTa (Base/Large), RADAR, MAGE classifier, DetectGPT, Fast-DetectGPT, Binoculars, GLTR, GPTZero
- **Attacks:** Simple paraphrasing (single-pass), recursive paraphrasing, DIPPER paraphrasing, adversarial paraphrasing
- **Paraphrasers:** DIPPER (T5-11B), LLaMA-3-8B-Instruct, GPT-3.5/4

## Evaluation Metrics

- **AUC-ROC:** Area under ROC curve for detection
- **T@1%F (TPR@1%FPR):** True positive rate at 1% false positive rate — key metric for practical deployment
- **T@5%F, T@10%F:** Relaxed FPR thresholds
- **F1-score:** Macro F1 for classification tasks
- **Text quality:** GPT-4o automated ratings (1-5 scale), perplexity, BLEU/self-BLEU
- **Semantic preservation:** Cosine similarity, Word Mover's Distance, Jaccard similarity

## Datasets in the Literature

| Dataset | Papers Using It | Task | Size |
|---------|----------------|------|------|
| MAGE | Adversarial Paraphrasing, MAGE | Detection benchmark | 437K samples, 7 LLM families |
| RAID | PADBen, multiple | Detection benchmark | 10M+ documents, 11 LLMs, 12 attack types |
| MRPC/PAWS/HLPC | PADBen | Paraphrase corpus source | Combined ~16K texts |
| Custom scientific ideas | Erosion | Idea attribution | 28,764 paraphrased versions from 846 papers |
| DIPPER-generated | DIPPER paper | Paraphrase attack eval | Variable size, controllable diversity |

## Gaps and Opportunities

1. **No study directly models "bullying" as iterative human rejection:** Existing work uses automated detector feedback or automated recursive paraphrasing. The specific scenario of a human repeatedly saying "this sounds too AI" and the LLM revising has not been explicitly studied.
2. **Single-prompt vs. iterative comparison is underexplored:** Adversarial Paraphrasing compares to "simple paraphrasing" but not to explicit "write like a human" single-prompt instructions.
3. **Feature analysis during iterative revision is limited:** PADBen's embedding analysis is closest, but doesn't analyze what specific model features/activations change during iterative rejection.
4. **The "bullying" framing connects to jailbreaking literature** (PAIR) but hasn't been applied to detection evasion in conversational settings.

## Recommendations for Experiment Design

### Recommended Datasets
1. **RAID** (`liamdugan/raid` on HuggingFace) — Primary benchmark with human+AI text across multiple LLMs and domains
2. **MAGE** (`yaful/MAGE` on HuggingFace) — Rich diversity of text sources, used in Adversarial Paraphrasing paper

### Recommended Baselines
1. **Single-prompt instruction:** "Write this text so it sounds more human/natural" (one-shot)
2. **Simple paraphrasing:** Single-pass LLM paraphrase without feedback
3. **Recursive paraphrasing:** Multiple passes of paraphrasing without feedback
4. **Iterative rejection ("bullying"):** Multiple rounds with feedback like "this still sounds like AI, try again"

### Recommended Detectors
- OpenAI-RoBERTa-Large (trained classifier)
- RADAR (adversarially robust)
- Fast-DetectGPT (zero-shot, efficient)
- Binoculars (zero-shot)
- GPTZero (commercial, widely used)

### Recommended Metrics
- T@1%F (primary), AUC-ROC, F1
- Text quality: perplexity, GPT-4o ratings
- Semantic preservation: cosine similarity to original

### Methodological Considerations
- Control for text length (100-500 tokens, as in Adversarial Paraphrasing)
- Use multiple LLMs as generators (GPT-4, Claude, LLaMA)
- Track detection scores across iterations to show progressive evasion
- Compare "bullying" feedback prompts vs. generic "rewrite" prompts vs. detector-guided approaches
- The key insight from Adversarial Paraphrasing: simple paraphrasing can *increase* detection — this must be controlled for
