# Evaluation, Metrics and Medical Validation

Training metrics are useful diagnostics, but **they are not clinical performance claims**.

## Implemented training-time metrics

| Stage | Logged metrics | Interpretation |
|---|---|---|
| Healthcare pretraining | next-token training CE, validation CE, validation perplexity, processed tokens/sec | Language-model fit to screened pretraining text |
| Medical SFT | answer-only training CE, held-out answer-only validation CE and perplexity, supervised token count | Completion modeling on held-out medical prompts |

The SFT script computes `val_completion_ppl = exp(val_completion_ce)` with an overflow cap. Cross-entropy is a token prediction objective; a falling curve does **not** establish factual accuracy, safe clinical advice, or diagnostic reliability.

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
