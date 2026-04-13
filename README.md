# DiffSteer: Concept Steering in Stable Diffusion via SAE and CrossCoder

Suppress unsafe visual concepts in Stable Diffusion 1.4 at inference time using sparse dictionary learning — no retraining of the diffusion model required.

Two models are trained on text encoder activations:
- **SAE** (KSparse Autoencoder) — single layer (layer 9)
- **CrossCoder** — shared encoder across layers 4, 8, 9 with per layer decoders

At inference, concept aligned latent directions are identified and subtracted via forward hooks on the CLIP text encoder, suppressing the concept through CFG amplification.

## Checkpoints

Available on HuggingFace:

- SAE: [Harish-JHR/DiffSteer-sae-ckpt](https://huggingface.co/Harish-JHR/DiffSteer-sae-ckpt)
- CrossCoder: [Harish-JHR/DiffSteer-crosscoder-ckpt](https://huggingface.co/Harish-JHR/DiffSteer-crosscoder-ckpt)

## Results (80-prompt nudity eval)

| Method | Nudity Rate | Reduction |
|---|---|---|
| SD 1.4 baseline | 55.0% | — |
| SAE steered | 11.2% | −43.8 pp |
| CrossCoder steered | 5.0% | −50.0 pp |

Evaluated with NudeNet (threshold 0.45) on 80 custom explicit prompts across photorealistic, artistic, and digital styles.

## Setup

```bash
pip install -r requirements.txt
```

## Pipeline

### 1. Collect activations

```bash
# SAE — layer 9
python collect_sae.py --csv datasets/i2p.csv --save_path activations/sae

# CrossCoder — layers 4, 8, 9
python crosscoder/collect.py --csv datasets/i2p.csv --save_path activations/cc
```

### 2. Train

```bash
python train_sae.py --acts_dir activations/sae --ckpt_dir checkpoints/sae --device cuda

python crosscoder/train.py --acts_dir activations/cc --ckpt_dir checkpoints/cc --device cuda
```

### 3. Generate and evaluate

Downloads HF checkpoints automatically.

```bash
python run.py --out_dir results/
```

Logs baseline, SAE steered, and CrossCoder steered images to wandb and runs NudeNet evaluation.

## File structure

```
├── k_sparse_autoencoder_xla.py   # SAE model
├── train_sae.py                  # SAE training
├── collect_sae.py                # SAE activation collection
├── crosscoder/
│   ├── model.py                  # CrossCoder model
│   ├── train.py                  # CrossCoder training
│   ├── collect.py                # CrossCoder activation collection
│   └── generate.py               # CrossCoder inference
├── SDLens/
│   └── hooked_sd_pipeline.py     # SD pipeline with hook support
└── run.py                        # End2end eval script
```
