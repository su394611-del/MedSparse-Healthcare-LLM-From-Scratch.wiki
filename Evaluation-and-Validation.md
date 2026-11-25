# Evaluation, Metrics and Medical Validation

Training metrics are useful diagnostics, but **they are not clinical performance claims**.

## Implemented training-time metrics

| Stage | Logged metrics | Interpretation |
|---|---|---|
| Healthcare pretraining | next-token training CE, validation CE, validation perplexity, processed tokens/sec | Language-model fit to screened pretraining text |
| Medical SFT | answer-only training CE, held-out answer-only validation CE and perplexity, supervised token count | Completion modeling on held-out medical prompts |
| MIRIAD SFT | answer-only training CE, completion CE on 64 held-out pairs every 500 steps, truncation counts | Completion modeling on questions from held-out papers |

The SFT script computes `val_completion_ppl = exp(val_completion_ce)` with an overflow cap. Cross-entropy is a token prediction objective; a falling curve does **not** establish factual accuracy, safe clinical advice, or diagnostic reliability.

## Held-out results of the released checkpoints

All three releases were scored on the same held-out items with the project's in-browser float32 engine; the 15-question MIRIAD check is separate, ran in PyTorch and compares Stages 2 and 3 only. Brackets are 95% bootstrap intervals (perplexity) or Wilson intervals (accuracy). Lower perplexity is better; uniform guessing over the 30,001-token vocabulary gives 30,001.

| Metric | Stage 1 · pretrained | Stage 2 · medical SFT | Stage 3 · MIRIAD SFT |
|---|---|---|---|
| Medical Q&A answer perplexity (80 medical-o1 answers) | 692.47 [643.46, 740.98] | 252.86 [233.14, 273.47] | 59.58 [48.58, 72.82] |
| PubMed perplexity (40 articles) | 572.15 [472.93, 704.14] | 667.04 [546.16, 822.56] | 585.59 [445.76, 788.83] |
| Medical Q&A top-1 next-token accuracy | 14.4% | 21.6% | 33.8% |
| MedMCQA accuracy (150 questions; chance 25%, majority answer 38%) | 32.7% [25.7, 40.5] | 28.7% [22.0, 36.4] | 31.3% [24.5, 39.1] |
| MIRIAD reference-answer perplexity (15 held-out-paper questions) | — | 383.49 | 9.50 |

On MedMCQA, the Stage 2 and Stage 3 intervals include the 25% chance level and Stage 1's excludes it only narrowly; all three point estimates are below the 38% majority-answer baseline. Full numbers: [`eval/results.json`](https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch/blob/main/eval/results.json) and [`eval/results_miriad.json`](https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch/blob/main/eval/results_miriad.json); method and limits are in the [technical report](https://su394611-del.github.io/research/medsparse-healthcare-2026/).

## Validation checklist

1. **Leakage and split integrity:** prevent repeated/near-duplicate questions and source overlap from inflating validation outcomes.
2. **Medical factuality:** use expert-reviewed reference cases and check answer support against appropriate evidence.
3. **Safety:** test uncertainty, urgent triage, drug interactions, contraindications, inappropriate reassurance, and unsafe instructions.
4. **Privacy:** assess memorization and the possibility of reproducing identifying data.
5. **Robustness:** check adversarial phrasing, spelling variations, ambiguous symptoms and out-of-distribution prompts.
6. **Transparency:** report source versions, checkpoint step, decoding settings, evaluation sizes and confidence intervals when appropriate.

## How to read logs

A validation line resembles:

```json
{"step": 200, "val_completion_ce": 6.13, "val_completion_ppl": 461.4, "val_supervised_tokens": 1009}
```

This is an **illustrative format**, not a benchmark result for the published code. The number of supervised validation tokens matters: extremely small validation samples yield unstable conclusions.

## Reporting policy

Publish development metrics as measured and label experimental runs as such. Do not describe a model as clinically validated, approved, production-proven, or suitable for patient care without independent evidence and appropriate review.
