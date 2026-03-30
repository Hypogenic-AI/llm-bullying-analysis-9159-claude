# LLM Bullying: Iterative Rejection for AI Detection Evasion

Empirical study of whether repeatedly rejecting LLM outputs as "too AI-sounding" produces text that evades AI detectors more effectively than single-shot humanization instructions.

## Key Findings

- **Bullying works, but non-monotonically.** At their best iteration, bullied texts drop from 0.87 to 0.46 AI detection score (55% pass as human), far outperforming single-shot humanization (17.5% pass rate).
- **The first rejection is the most effective.** Iteration 1 produces the lowest detection scores most frequently. Continued bullying causes detection scores to rebound.
- **Recursive paraphrasing makes things worse.** "Rewrite this" without rejection feedback increases detection scores, confirming prior work (Cheng et al., 2025).
- **Surface markers are eliminated but deep patterns persist.** Bullied text has zero AI phrases, higher readability (Flesch 70 vs 8), and shorter sentences — but robust detectors still catch it.
- **Model-dependent effects.** GPT-4.1 shows the bullying effect; Claude Sonnet 4 text remains detected at 0.999+ regardless of condition.

## Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install openai transformers torch numpy pandas matplotlib seaborn scipy tqdm sentence-transformers

# Set API keys
export OPENAI_API_KEY=...
export OPENROUTER_KEY=...

# Run experiments
python src/experiment.py           # GPT-4.1 (40 prompts, ~45 min)
python src/experiment_openrouter.py # Claude (15 prompts, ~40 min)

# Analyze
python src/analyze.py              # Score with detector + statistics
python src/analyze_dual_detector.py # Cross-validate with RoBERTa-Large
python src/quality_analysis.py     # Text quality metrics

# Visualize
python src/visualize.py            # Main plots
python src/visualize_extra.py      # Quality + dual-detector plots
```

## File Structure

```
├── REPORT.md                      # Full research report
├── planning.md                    # Experimental design
├── src/
│   ├── experiment.py              # GPT-4.1 experiment
│   ├── experiment_openrouter.py   # Claude experiment
│   ├── detector.py                # RoBERTa-Base AI detector
│   ├── detector_roberta_large.py  # RoBERTa-Large AI detector
│   ├── analyze.py                 # Statistical analysis
│   ├── analyze_dual_detector.py   # Dual-detector cross-validation
│   ├── analyze_claude.py          # Claude-specific analysis
│   ├── quality_analysis.py        # Text quality metrics
│   ├── visualize.py               # Main visualizations
│   └── visualize_extra.py         # Additional plots
├── results/
│   ├── generation_results.json    # GPT-4.1 raw outputs
│   ├── generation_results_claude.json # Claude raw outputs
│   ├── scored_results.csv         # Detection scores
│   ├── statistics.json            # Statistical test results
│   ├── quality_metrics.csv        # Text quality data
│   └── plots/                     # All visualizations
├── papers/                        # Downloaded research papers
├── datasets/                      # RAID and MAGE samples
└── literature_review.md           # Comprehensive literature review
```

## Hardware
- 2× NVIDIA RTX 3090 (24GB)
- API costs: ~$25 total
