# Downloaded Papers

## Tier 1: Directly Relevant (Iterative Evasion & Paraphrase Attacks)

1. **Adversarial Paraphrasing: A Universal Attack for Humanizing AI-Generated Text**
   - Authors: Cheng, Sadasivan, Saberi, Saha, Feizi
   - Year: 2025 (NeurIPS 2025)
   - File: cheng_2025_adversarial_paraphrasing.pdf
   - arXiv: 2506.07001
   - Why relevant: Detector-guided token selection during paraphrasing reduces detection by 87.88% avg. Shows simple paraphrasing can *increase* detection.

2. **PADBen: Evaluating AI Text Detectors Against Paraphrase Attacks**
   - Authors: Zha, Min, Shanu
   - Year: 2025
   - File: zha_2025_padbench_paraphrase_attack_benchmark.pdf
   - arXiv: 2511.00416
   - Why relevant: First benchmark for iterative paraphrase attacks. Reveals "intermediate laundering region" mechanism.

3. **The Erosion of LLM Signatures After Iterative Paraphrasing**
   - Authors: Shahriar, Ayoobi, Mukherjee
   - Year: 2025
   - File: shahriar_2025_erosion_llm_signatures.pdf
   - arXiv: 2512.05311
   - Why relevant: Quantifies 25.4% detection decline over 5 paraphrasing stages on scientific ideas.

4. **SICO: Large Language Models can be Guided to Evade AI-Generated Text Detection**
   - Authors: Lu, Liu, He, Tang
   - Year: 2023
   - File: lu_2023_sico_guided_evasion.pdf
   - arXiv: 2305.10847
   - Why relevant: Optimized prompt construction for evasion; iteratively constructed prompts beat naive instructions.

5. **Paraphrasing Evades Detectors (DIPPER)**
   - Authors: Krishna, Song, Karpinska, Wieting, Iyyer
   - Year: 2023 (NeurIPS 2023)
   - File: krishna_2023_dipper_paraphrasing_evades_detectors.pdf
   - arXiv: 2303.13408
   - Why relevant: Foundational paraphrase attack work. DIPPER model available for generating paraphrases.

6. **Ship of Theseus: Paraphrasing in LLM-Generated Texts**
   - Authors: Tripto et al.
   - Year: 2023 (ACL 2024)
   - File: tripto_2023_ship_of_theseus_paraphrasing.pdf
   - arXiv: 2311.08374
   - Why relevant: Studies progressive authorship erosion through successive paraphrasing iterations.

## Tier 2: Iterative Refinement & LLM Feedback

7. **Self-Refine: Iterative Refinement with Self-Feedback**
   - Authors: Madaan et al.
   - Year: 2023
   - File: madaan_2023_self_refine.pdf
   - arXiv: 2303.17651
   - Why relevant: Foundational iterative self-refinement framework. ~20% improvement over single-pass.

8. **PAIR: Jailbreaking Black Box LLMs in Twenty Queries**
   - Authors: Chao et al.
   - Year: 2023
   - File: chao_2023_pair_jailbreaking.pdf
   - arXiv: 2310.08419
   - Why relevant: Iterative prompt refinement ("bullying") in jailbreaking context; same core mechanism.

## Tier 3: Detection Methods (Baselines & Context)

9. **RADAR: Robust AI-Text Detection via Adversarial Learning**
   - Authors: Hu, Chen, Ho
   - Year: 2023
   - File: hu_2023_radar_robust_detection.pdf
   - arXiv: 2307.02599
   - Why relevant: Key baseline detector, adversarially trained for robustness to paraphrasing.

10. **Can AI-Generated Text be Reliably Detected?**
    - Authors: Sadasivan et al.
    - Year: 2023
    - File: sadasivan_2023_can_ai_text_be_detected.pdf
    - arXiv: 2303.11156
    - Why relevant: Theoretical limits of detection; recursive paraphrasing stress tests.

11. **Watermarks in the Sand: Impossibility of Strong Watermarking**
    - Authors: Zhang et al.
    - Year: 2023
    - File: zhang_2023_watermarks_in_sand.pdf
    - arXiv: 2311.04378
    - Why relevant: Proves strong watermarking is impossible; theoretical support for iterative evasion.

12. **DetectGPT: Zero-Shot Detection via Probability Curvature**
    - Authors: Mitchell et al.
    - Year: 2023
    - File: mitchell_2023_detectgpt.pdf
    - arXiv: 2301.11305
    - Why relevant: Key baseline zero-shot detector.

13. **Fast-DetectGPT: Efficient Zero-Shot Detection**
    - Authors: Bao et al.
    - Year: 2024 (ICLR 2024)
    - File: bao_2024_fast_detectgpt.pdf
    - arXiv: 2310.05130
    - Why relevant: Improved zero-shot detector baseline.
