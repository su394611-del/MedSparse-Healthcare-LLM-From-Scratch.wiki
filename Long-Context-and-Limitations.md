# Long Context, Scale and Limitations

The repository includes experimental architecture presets, but **configured maximum sequence length is not the same as proven usable context**.

## Attention modes

- `global`: causal attention over the visible sequence (subject to compute and runtime constraints).
- `sliding`: bounded local context per query. The code chunks attention computation, but a large configured position index does not supply global access to all preceding tokens.

The experimental million-position JSON is an **architecture experiment**, not evidence of million-token information access, long-context robustness or performance at that length. Evaluations such as controlled retrieval, needle-in-a-haystack tests, long-document consistency and reasoning accuracy would be required to support those claims.

## Model size and evidence

The repository contains different architectural parameter profiles. The documented SFT run reported **38,779,008 trainable parameters**; large configurations should be described as **configurations**, not pretrained deliverables, unless the checkpoint and training records are actually available and verified.

## Scope boundaries

- Not official Mistral/Mixtral pretrained weights; checkpoint formats are project-specific.
- No fused expert dispatch, production-grade expert-parallel implementation, or general distributed context-parallel backend is claimed.
- No demonstrated clinical safety, regulatory approval, or patient-facing diagnostic performance.
- Dataset license metadata and keyword screens do not replace legal, privacy or medical-source review.
- Streaming resume restores step and optimizer state but not an exact dataset cursor position.

For positive, reproducible claims, use [Testing and Reproducibility](Testing-and-Reproducibility) and [Evaluation and Validation](Evaluation-and-Validation).
