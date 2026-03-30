# Cloned Repositories

## 1. Adversarial Paraphrasing
- **URL:** https://github.com/chengez/Adversarial-Paraphrasing
- **Purpose:** Detector-guided paraphrase attack framework (NeurIPS 2025)
- **Location:** code/adversarial-paraphrasing/
- **Key files:** Main attack implementation with LLaMA-3-8B paraphraser
- **How to use:** Provides the adversarial paraphrasing algorithm — token-level detector-guided text generation. Can be adapted for our iterative rejection experiments as a comparison baseline.
- **Dependencies:** PyTorch, Transformers, requires GPU for LLaMA-3-8B

## 2. PADBen Paraphrase Attack Benchmark
- **URL:** https://github.com/JonathanZha47/PadBen-Paraphrase-Attack-Benchmark
- **Purpose:** Benchmark for evaluating detectors against iterative paraphrase attacks
- **Location:** code/padben-benchmark/
- **Key files:** Benchmark data generation pipeline, evaluation scripts, 5-task evaluation framework
- **How to use:** Provides the iterative paraphrasing pipeline and detector evaluation code. The five-type text taxonomy (human, LLM-gen, human-paraphrased, LLM-paraphrased, iteratively-paraphrased) is directly relevant.
- **Dependencies:** Transformers, various detector model weights

## 3. DIPPER Paraphrases (AI Detection Paraphrases)
- **URL:** https://github.com/martiansideofthemoon/ai-detection-paraphrases
- **Purpose:** DIPPER T5-11B paraphrase model and detection evasion experiments (NeurIPS 2023)
- **Location:** code/dipper-paraphrases/
- **Key files:** Paraphrase generation scripts, detection evaluation, retrieval defense
- **How to use:** DIPPER model (`kalpeshk2011/dipper-paraphraser-xxl` on HF) generates paraphrases at controllable diversity levels. Use as baseline paraphrasing approach.
- **Dependencies:** T5 model (11B params), requires significant GPU memory

## 4. Erosion of LLM Signatures
- **URL:** https://github.com/sadat1971/Erosion_LLM_Signatures
- **Purpose:** Multi-stage cascaded paraphrasing of scientific ideas with detection evaluation
- **Location:** code/erosion-llm-signatures/
- **Key files:** Paraphrasing pipeline, classifier training scripts, dataset
- **How to use:** Provides the cascaded paraphrasing methodology and evaluation framework. Dataset of 28,764 paraphrased scientific ideas available.
- **Dependencies:** PyTorch, Transformers, OpenAI/Anthropic API keys for generation
