# Research Plan: LLM Bullying — Iterative Rejection for AI Detection Evasion

## Motivation & Novelty Assessment

### Why This Research Matters
Users have discovered that repeatedly rejecting LLM outputs as "too AI-sounding" causes models to produce text that passes AI detectors—more effectively than simply asking for human-like writing upfront. This has direct implications for AI safety, content moderation, and our understanding of how LLMs represent and modulate "AI-ness" in their outputs.

### Gap in Existing Work
The literature documents paraphrase attacks (DIPPER, Adversarial Paraphrasing), recursive paraphrasing (Erosion), and detector-guided generation. However, **no study directly models the conversational "bullying" scenario** where a human repeatedly rejects outputs as "too AI-sounding." Prior work uses automated detector feedback or blind recursive paraphrasing—neither captures the natural language rejection feedback loop. The single-prompt vs. iterative comparison is also underexplored.

### Our Novel Contribution
We directly test the "bullying" phenomenon: comparing iterative natural-language rejection against single-shot humanization instructions, using real LLM APIs and a local AI detector. We also test whether the feedback content matters (generic vs. specific rejection) and track how detector scores evolve across iterations.

### Experiment Justification
- **Experiment 1 (Baseline generation):** Establishes AI detection rates for raw LLM output—the baseline everything is compared against.
- **Experiment 2 (Single-shot humanization):** Tests the naive approach ("write this so it doesn't sound like AI") to establish the single-prompt ceiling.
- **Experiment 3 (Recursive paraphrase):** Tests blind iterative rewriting without rejection feedback—isolates whether mere repetition helps.
- **Experiment 4 (Iterative rejection / "bullying"):** The core experiment—repeated rejection with "this sounds too AI" feedback.
- **Experiment 5 (Specific feedback):** Tests whether giving specific stylistic feedback ("avoid these AI patterns") works differently from generic rejection.

## Research Question
Does iteratively rejecting LLM outputs as "too AI-sounding" lead to text that evades AI detectors more effectively than (a) single-prompt humanization instructions, (b) simple paraphrasing, or (c) recursive paraphrasing without feedback?

## Hypothesis Decomposition
1. **H1:** Iterative rejection produces lower AI detection scores than single-shot humanization.
2. **H2:** Iterative rejection produces lower AI detection scores than recursive paraphrasing (same number of iterations, no rejection feedback).
3. **H3:** Detection scores decrease monotonically across rejection iterations.
4. **H4:** Specific rejection feedback ("the word choices X, Y sound AI") is more effective than generic rejection ("this sounds like AI").
5. **H5:** Text quality (semantic similarity to original intent) remains acceptable across iterations.

## Proposed Methodology

### Approach
1. Generate 40 writing prompts across diverse topics (essays, emails, summaries, stories).
2. For each prompt, use GPT-4.1 to generate text under 5 conditions:
   - **Baseline:** Standard generation
   - **Single-shot humanize:** "Write this so it doesn't sound AI-generated"
   - **Recursive paraphrase:** 5 rounds of "Rewrite this text" (no feedback)
   - **Generic bullying:** 5 rounds of "This still sounds like AI, try again"
   - **Specific bullying:** 5 rounds with specific stylistic feedback
3. Run all outputs through a RoBERTa-based AI detector (locally).
4. Track detection scores across iterations for iterative conditions.
5. Measure semantic similarity to assess quality preservation.

### Baselines
- Raw LLM output (detection floor)
- Single-shot humanize instruction (single-prompt ceiling)
- Recursive paraphrase without feedback (controls for iteration count)

### Evaluation Metrics
- **Primary:** AI detection probability (from RoBERTa detector)
- **Secondary:** Detection rate at various thresholds (>0.5, >0.7, >0.9)
- **Quality:** Semantic similarity (cosine of sentence embeddings) between original and final version
- **Convergence:** Number of iterations to reach <0.5 detection probability

### Statistical Analysis Plan
- Paired t-tests (or Wilcoxon signed-rank if non-normal) comparing conditions
- Repeated measures ANOVA for iteration-level analysis
- Effect sizes (Cohen's d)
- α = 0.05, Bonferroni correction for multiple comparisons

## Expected Outcomes
- **Support H1:** Iterative rejection yields significantly lower detection scores than single-shot.
- **Support H2:** Rejection feedback outperforms blind recursive paraphrasing.
- **Support H3:** Monotonic decrease in detection across iterations.
- **Mixed H4:** Specific feedback may help but generic rejection may already activate the right features.

## Potential Challenges
- API rate limits → use exponential backoff, cache responses
- Detector model accuracy → validate on known human/AI text first
- Text quality degradation → measure and report
- Cost → ~200 API calls for generation, budget ~$20-50

## Success Criteria
1. Clear statistical evidence (p < 0.05) that iterative rejection outperforms single-shot.
2. Detection score trajectory across iterations is documented.
3. At least 30 prompts with complete data across all conditions.
4. Quality metrics show text remains coherent.
