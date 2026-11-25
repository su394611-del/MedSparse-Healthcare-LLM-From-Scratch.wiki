# Getting Started

Follow the [repository README](https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch/blob/main/README.md) for supported dependencies. This page uses **PowerShell** for illustration; equivalent shell commands work elsewhere.

## 1. Clone and install

```powershell
git clone https://github.com/su394611-del/MedSparse-Healthcare-LLM-From-Scratch.git
Set-Location MedSparse-Healthcare-LLM-From-Scratch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

If the system requires a platform-specific PyTorch distribution, follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) and confirm that the intended runtime is available. Do not assume that a generic dependency installation selects the appropriate runtime.

## 2. Confirm imports and available arguments

```powershell
python -c "from mixtral_lab import MixtralLM, ModelConfig; print('Model import OK')"
python -m scripts.pretrain_healthcare --help
python -m scripts.finetune_medical --help
python -m pytest -q
```

## 3. Run a released checkpoint or smoke-test the pipeline

The released MedSparse model has 38,779,008 parameters. Download the [pretrained bundle](https://huggingface.co/sudhanshu42844/medsparse-healthcare-pretrained-from-scratch), the [medical SFT bundle](https://huggingface.co/sudhanshu42844/medsparse-healthcare-medical-sft), or the [MIRIAD SFT bundle](https://huggingface.co/sudhanshu42844/medsparse-healthcare-miriad-sft). Each contains `load_model.py`, `model.safetensors`, `config.json`, and `tokenizer.json`. Run the native loader from the downloaded bundle. Follow the usage instructions on the selected model card.

To exercise pretraining and full SFT on a CPU using the bundled synthetic data:

```powershell
python -m scripts.two_stage_smoke --pretrain-steps 1 --sft-steps 1
```

## 4. Understand the build order

1. Audit eligible healthcare corpus records.
2. Train or load a healthcare-domain tokenizer, and validate its special-token IDs.
3. Choose a model configuration whose `vocab_size` exactly matches the tokenizer.
4. Run **Stage 1: pretraining from random weights**.
5. Inspect the Stage 1 checkpoint and manifest.
6. Run **Stage 2: full-parameter medical SFT** with the **same tokenizer and architecture**.
7. Continue from Stage 2 for **Stage 3: MIRIAD SFT**. The resume issue means unique row coverage is unverified. See the [technical report](https://su394611-del.github.io/research/medsparse-healthcare-2026/) for the run details.
8. Evaluate, review provenance, and record limitations.

See [Tokenizer](Tokenizer), [Pretraining from Scratch](Pretraining-from-Scratch), [Medical SFT](Medical-SFT) and [MIRIAD SFT](MIRIAD-SFT) for details. To try the models without installing anything, use the [in-browser demo](https://huggingface.co/spaces/sudhanshu42844/medsparse-healthcare-demo).

## 5. Inspect the released architecture

```powershell
python -m scripts.inspect_model --config configs/healthcare_moe_single.json
```

The command above only inspects the example architecture. **Do not substitute a different configuration when loading a pretrained checkpoint.** Use the exact architecture and tokenizer associated with that checkpoint.
