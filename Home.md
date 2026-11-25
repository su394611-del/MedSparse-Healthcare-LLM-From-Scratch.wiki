# MedSparse Healthcare LLM — Engineering Wiki

*MedSparse Healthcare was formerly published as Mixtral Healthcare; old links redirect.*

**End-to-end implementation of a Mixtral-style sparse Mixture-of-Experts (MoE) causal language model built from random weights with PyTorch, healthcare-domain pretraining, full-parameter medical supervised fine-tuning (SFT), a further full-parameter SFT on MIRIAD 5.8M, checkpointing and evaluation.**

This Wiki documents the implementation in the [source repository](https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch) and complements its [README](https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch/blob/main/README.md).

## Pipeline

```text
Healthcare publications (Hugging Face)
         │
         ▼
Corpus audit → eligibility screening → healthcare BPE tokenizer
         │
         ▼
Random initialization → sparse MoE next-token pretraining
         │
         ▼
Stage 1 checkpoint (model + optimizer + architecture metadata)
         │
         ├───────────────┐
         ▼               ▼
Medical QA instructions  Validation / review
         │
         ▼
Full-parameter completion-only SFT (new optimizer)
         │
         ▼
Stage 2 checkpoint
         │
         ▼
Full-parameter SFT using MIRIAD research Q&A
         │
         ▼
Stage 3 checkpoint → held-out evaluation
```

## Start here

| Topic | Documentation |
|---|---|
| Installation and project setup | [Getting Started](Getting-Started) |
| Decoder, RoPE, GQA, RMSNorm, MoE routing | [Architecture](Architecture) |
| Model profiles and configuration semantics | [Model Configuration](Model-Configuration) |
| Corpora, licensing and filtering | [Datasets and Governance](Datasets-and-Governance) |
| Healthcare BPE and token compatibility | [Tokenizer](Tokenizer) |
| Random-initialized Stage 1 | [Pretraining from Scratch](Pretraining-from-Scratch) |
| Full-weight Stage 2 | [Medical SFT](Medical-SFT) |
| Full-weight Stage 3 and its coverage limitation | [MIRIAD SFT](MIRIAD-SFT) · [model card](https://huggingface.co/sudhanshu42844/medsparse-healthcare-miriad-sft) |
| Saving, loading and continuation | [Checkpoints and Resume](Checkpoints-and-Resume) |
| Quality measurement and safeguards | [Evaluation and Validation](Evaluation-and-Validation) |
| Tests and repeatability | [Testing and Reproducibility](Testing-and-Reproducibility) |
| Experimental context claims | [Long Context and Limitations](Long-Context-and-Limitations) |
| Known failure modes | [Troubleshooting](Troubleshooting) |
| Source code navigation | [Repository Map](Repository-Map) |

## Scope and evidence

The repository contains **Mixtral-style architecture code**, not official Mixtral weights or a reproduction of the original model's training run. The supplied single-process training profile has **38,779,008 total parameters** according to its reported SFT log. The repository also contains **larger model configuration examples**; configuration presence alone does **not** establish pretrained weights, successful large-scale training, or medical competence.

The released checkpoints come from **5,000 optimizer steps of Stage 1 pretraining**, **2,000 optimizer steps of full-parameter medical SFT** (Stage 2) and **1,507,000 optimizer steps of full-parameter SFT on MIRIAD 5.8M** (Stage 3, the checkpoint with the lowest validation loss). Completion and metrics should always be established from saved manifests/checkpoints and evaluation records; held-out results for all three are in [Evaluation and Validation](Evaluation-and-Validation) and the [technical report](https://su394611-del.github.io/research/medsparse-healthcare-2026/).

> **Medical safety:** A language-model training pipeline is not a diagnostic device. Cross-entropy, perplexity, and software tests do not demonstrate clinical validity. Do not use model output for clinical decisions without qualified human review and appropriate validation.

<!-- BEGIN MIXTRAL MERMAID WIKI LINKS -->
## Architecture diagrams

- [High-Level Design (HLD)](High-Level-Design) — end-to-end healthcare pretraining and SFT workflow
- [Low-Level Design (LLD)](Low-Level-Design) — native decoder, attention, MoE and optimizer
<!-- END MIXTRAL MERMAID WIKI LINKS -->
