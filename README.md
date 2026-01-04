# CycleGAN: Unpaired Image-to-Image Translation (Photo ↔ Monet)

A complete, reproducible implementation of CycleGAN for unpaired image-to-image translation between photographs and Monet-style paintings.

**Dataset**: Kaggle "I'm Something of a Painter Myself" competition
**Compute**: Kaggle GPU (T4/P100) single GPU
**Framework**: PyTorch

## Table of Contents

1. [Project Overview](#project-overview)
2. [Installation](#installation)
3. [Dataset Setup](#dataset-setup)
4. [Quick Start](#quick-start)
5. [CLI Reference](#cli-reference)
6. [Ablation Experiments](#ablation-experiments)
7. [Evaluation](#evaluation)
8. [Output Structure](#output-structure)
9. [Kaggle Runner](#kaggle-runner)
10. [Code Review Checklist](#code-review-checklist)
11. [Troubleshooting](#troubleshooting)

---

## Project Overview

CycleGAN enables unpaired image-to-image translation using cycle consistency loss. This implementation translates:
- **Photo → Monet**: Transform real photographs into Monet-style paintings
- **Monet → Photo**: Transform Monet paintings into photorealistic images

### Architecture

**Generator (ResNet-based)**:
- 7x7 initial convolution → Downsampling → 9 Residual blocks → Upsampling → 7x7 output
- Instance Normalization, Reflection Padding, Tanh activation

**Discriminator (PatchGAN 70x70)**:
- 4 convolutional layers with increasing filters (64→128→256→512)
- Instance Normalization (except first layer), LeakyReLU activation
- Outputs NxN grid of real/fake predictions

### Loss Functions

1. **Adversarial Loss (LSGAN)**: MSE-based for stability
2. **Cycle Consistency Loss**: L1 between original and reconstructed
3. **Identity Loss** (optional): L1 for color preservation

---

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

**Dependencies**:
- PyTorch >= 1.10.0
- torchvision >= 0.11.0
- torchmetrics >= 0.7.0
- Pillow, NumPy, PyYAML, tqdm, matplotlib, scipy

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "from src.models import ResNetGenerator; print('Models OK')"
```

---

## Dataset Setup

### Kaggle Dataset

The project expects the Kaggle "I'm Something of a Painter Myself" dataset:

```
data_dir/
├── monet_jpg/     # ~300 Monet paintings (Domain A)
│   ├── 00001.jpg
│   ├── 00002.jpg
│   └── ...
└── photo_jpg/     # ~7000 photographs (Domain B)
    ├── 00001.jpg
    ├── 00002.jpg
    └── ...
```

**On Kaggle**, the data is at: `/kaggle/input/gan-getting-started/`

**Locally**, download from: https://www.kaggle.com/competitions/gan-getting-started/data

---

## Quick Start

### Baseline Training

```bash
python src/train.py \
    --data_dir /kaggle/input/gan-getting-started \
    --run_name baseline \
    --epochs 200 \
    --image_size 256 \
    --lambda_cycle 10 \
    --use_identity
```

### Generate Translations

```bash
# Photo to Monet
python src/infer.py \
    --checkpoint outputs/baseline/checkpoints/latest.pth \
    --input_dir /path/to/photos \
    --output_dir outputs/monet_generated \
    --direction A2B
```

### Evaluate FID

```bash
python src/eval_fid.py \
    --real_dir /kaggle/input/gan-getting-started/monet_jpg \
    --fake_dir outputs/baseline/generated_monet
```

---

## CLI Reference

### train.py

```
usage: train.py [-h] --data_dir DATA_DIR [--output_dir OUTPUT_DIR]
                [--run_name RUN_NAME] [--image_size {128,256}]
                [--ngf NGF] [--ndf NDF] [--n_residual N_RESIDUAL]
                [--epochs EPOCHS] [--batch_size BATCH_SIZE] [--lr LR]
                [--beta1 BETA1] [--beta2 BETA2]
                [--lr_decay_start LR_DECAY_START]
                [--lambda_cycle LAMBDA_CYCLE]
                [--lambda_identity LAMBDA_IDENTITY]
                [--use_identity] [--no_identity]
                [--amp] [--seed SEED] [--resume RESUME]
                [--save_freq SAVE_FREQ] [--sample_freq SAMPLE_FREQ]
                [--num_workers NUM_WORKERS] [--buffer_size BUFFER_SIZE]

Key Arguments:
  --data_dir          Path to dataset (required)
  --run_name          Experiment name (default: cyclegan_run)
  --image_size        128 or 256 (default: 256)
  --epochs            Training epochs (default: 200)
  --lambda_cycle      Cycle loss weight (default: 10.0)
  --use_identity      Enable identity loss (default: True)
  --no_identity       Disable identity loss
  --amp               Enable mixed precision
  --resume            Resume from checkpoint
```

### infer.py

```
usage: infer.py [-h] --checkpoint CHECKPOINT --input_dir INPUT_DIR
                --output_dir OUTPUT_DIR [--direction {A2B,B2A}]
                [--image_size IMAGE_SIZE] [--batch_size BATCH_SIZE]

Key Arguments:
  --checkpoint        Path to model checkpoint (required)
  --input_dir         Directory with input images (required)
  --output_dir        Directory to save outputs (required)
  --direction         A2B (Photo→Monet) or B2A (Monet→Photo)
```

### eval_fid.py

```
usage: eval_fid.py [-h] --real_dir REAL_DIR --fake_dir FAKE_DIR
                   [--batch_size BATCH_SIZE] [--device DEVICE]

Key Arguments:
  --real_dir          Directory with real images (required)
  --fake_dir          Directory with generated images (required)
  --max_images        Limit images for faster evaluation
```

---

## Ablation Experiments

### A1: Cycle Consistency Weight (λ_cycle)

```bash
# λ_cycle = 5 (weaker cycle constraint)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_cycle_5 --lambda_cycle 5 --epochs 200

# λ_cycle = 10 (baseline)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_cycle_10 --lambda_cycle 10 --epochs 200

# λ_cycle = 20 (stronger cycle constraint)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_cycle_20 --lambda_cycle 20 --epochs 200
```

**Expected Impact**: Higher λ_cycle improves reconstruction but may reduce style transfer intensity.

### A2: Identity Loss On/Off

```bash
# With identity loss (baseline)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_identity_on --use_identity --epochs 200

# Without identity loss
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_identity_off --no_identity --epochs 200
```

**Expected Impact**: Identity loss helps preserve colors; without it, colors may shift.

### A3: Image Size

```bash
# 128x128 (faster, less detail)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_size_128 --image_size 128 --epochs 200

# 256x256 (baseline)
python src/train.py --data_dir /kaggle/input/gan-getting-started \
    --run_name ablation_size_256 --image_size 256 --epochs 200
```

**Expected Impact**: Larger images capture more detail but require more memory/time.

---

## Evaluation

### FID Score Interpretation

| FID Range | Quality |
|-----------|---------|
| < 50 | Excellent |
| 50-100 | Good |
| 100-150 | Moderate |
| > 150 | Poor |

### Running Evaluation

```bash
# After training, generate translations
python src/infer.py \
    --checkpoint outputs/baseline/checkpoints/latest.pth \
    --input_dir /kaggle/input/gan-getting-started/photo_jpg \
    --output_dir outputs/baseline/generated_monet \
    --direction A2B

# Compute FID
python src/eval_fid.py \
    --real_dir /kaggle/input/gan-getting-started/monet_jpg \
    --fake_dir outputs/baseline/generated_monet
```

---

## Output Structure

After training, outputs are organized as:

```
outputs/
└── run_name/
    ├── config.yaml           # Saved configuration
    ├── logs.txt              # Training logs
    ├── checkpoints/
    │   ├── checkpoint_epoch_0010.pth
    │   ├── checkpoint_epoch_0020.pth
    │   ├── latest.pth        # Most recent checkpoint
    │   ├── G_A2B_final.pth   # Final Photo→Monet generator
    │   └── G_B2A_final.pth   # Final Monet→Photo generator
    ├── samples/
    │   ├── epoch_0005.png    # Sample grids during training
    │   ├── epoch_0010.png
    │   └── ...
    └── metrics/
        └── training_metrics.json
```

### Sample Grid Layout

Each sample image shows: `Real_A | Fake_B | Rec_A | Real_B | Fake_A | Rec_B`

- Real_A: Original photo
- Fake_B: Photo → Monet translation
- Rec_A: Reconstructed photo (cycle)
- Real_B: Original Monet
- Fake_A: Monet → Photo translation
- Rec_B: Reconstructed Monet (cycle)

---

## Kaggle Runner

### Option 1: Kaggle Notebook

Use `notebooks/kaggle_runner.ipynb` directly on Kaggle.

### Option 2: Script Commands

```python
# In a Kaggle notebook cell:

# 1. Clone/upload repo (or copy files)
!pip install -q pyyaml torchmetrics tqdm

# 2. Verify data
import os
data_dir = '/kaggle/input/gan-getting-started'
print(f"Monet images: {len(os.listdir(f'{data_dir}/monet_jpg'))}")
print(f"Photo images: {len(os.listdir(f'{data_dir}/photo_jpg'))}")

# 3. Run training (reduce epochs for testing)
!python src/train.py \
    --data_dir /kaggle/input/gan-getting-started \
    --run_name kaggle_baseline \
    --epochs 50 \
    --save_freq 10 \
    --sample_freq 5

# 4. Generate final outputs
!python src/infer.py \
    --checkpoint outputs/kaggle_baseline/checkpoints/latest.pth \
    --input_dir /kaggle/input/gan-getting-started/photo_jpg \
    --output_dir outputs/kaggle_baseline/monet_generated \
    --direction A2B

# 5. Evaluate
!python src/eval_fid.py \
    --real_dir /kaggle/input/gan-getting-started/monet_jpg \
    --fake_dir outputs/kaggle_baseline/monet_generated
```

---

## Code Review Checklist

Before running experiments, verify:

### Setup
- [ ] All imports resolve correctly
- [ ] `requirements.txt` dependencies installed
- [ ] Dataset directory structure matches expected format
- [ ] GPU available and detected

### Reproducibility
- [ ] Seeds set in `train.py` (random, numpy, torch, cuda)
- [ ] Config saved to `outputs/run_name/config.yaml`
- [ ] Deterministic settings enabled (cudnn.deterministic=True)

### Training
- [ ] Checkpoints save/load correctly
- [ ] Resume from checkpoint works
- [ ] Learning rate decay activates at `lr_decay_start`
- [ ] Sample images generated at `sample_freq` intervals
- [ ] AMP flag works without errors

### Memory
- [ ] Batch size 1 fits in T4 GPU memory (16GB)
- [ ] No memory leaks over long training
- [ ] Replay buffer size reasonable (50)

### Outputs
- [ ] Sample grids show correct layout
- [ ] Checkpoint contains all model states
- [ ] Logs written to file and console
- [ ] Metrics JSON saved correctly

### Evaluation
- [ ] FID computation runs without OOM
- [ ] Inference produces valid images
- [ ] Direction flag (A2B/B2A) works correctly

### Quick Smoke Test (CPU)

```bash
# Test imports
python -c "from src.config import get_args; print('Config OK')"
python -c "from src.models import ResNetGenerator, PatchGANDiscriminator; print('Models OK')"
python -c "from src.losses import CycleGANLoss; print('Losses OK')"
python -c "from src.data import get_transforms; print('Data OK')"

# Test model creation
python -c "
from src.models import ResNetGenerator, PatchGANDiscriminator
import torch
G = ResNetGenerator(n_residual=9)
D = PatchGANDiscriminator()
x = torch.randn(1, 3, 256, 256)
print(f'G output: {G(x).shape}')
print(f'D output: {D(x).shape}')
print(f'G params: {sum(p.numel() for p in G.parameters()):,}')
print(f'D params: {sum(p.numel() for p in D.parameters()):,}')
"
```

---

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size (already 1 by default)
# Use mixed precision
python src/train.py --amp ...

# Use smaller image size
python src/train.py --image_size 128 ...
```

### Slow Training

```bash
# Increase num_workers
python src/train.py --num_workers 8 ...

# Use mixed precision
python src/train.py --amp ...
```

### Mode Collapse

- Increase `lambda_cycle` (try 15-20)
- Enable identity loss
- Check discriminator isn't too strong

### Color Shift

- Enable identity loss (`--use_identity`)
- Increase `lambda_identity` multiplier

### Training Instability

- Reduce learning rate
- Check for NaN in losses (reduce lr or disable AMP)
- Verify data loading (check sample images)

---

## References

- **CycleGAN Paper**: [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593)
- **Kaggle Competition**: [I'm Something of a Painter Myself](https://www.kaggle.com/c/gan-getting-started)
- **FID Paper**: [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500)

---

## License

This project is for educational purposes. The CycleGAN architecture is from Zhu et al. (2017).
