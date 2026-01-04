# Unpaired Image-to-Image Translation with CycleGAN: Photo ↔ Monet

**Author**: [Your Name]
**Date**: [Date]
**Course**: [Course Name]

---

## Abstract

This report presents an implementation of CycleGAN for unpaired image-to-image translation between photographs and Monet-style paintings. Using the Kaggle "I'm Something of a Painter Myself" dataset, we train a model capable of transforming real photographs into Monet-style artwork and vice versa. We evaluate our approach using the Fréchet Inception Distance (FID) metric and conduct ablation studies on key hyperparameters including cycle consistency weight, identity loss, and image resolution. Our baseline model achieves a FID score of **[TBD]**, demonstrating the effectiveness of cycle-consistent adversarial training for artistic style transfer.

**Keywords**: CycleGAN, Image-to-Image Translation, Generative Adversarial Networks, Style Transfer, Unpaired Learning

---

## 1. Introduction

### 1.1 Problem Definition

Image-to-image translation aims to learn a mapping between input images from a source domain and output images in a target domain. Traditional approaches require paired training data, which is often expensive or impossible to obtain. CycleGAN addresses this limitation by learning translations between two domains using only unpaired examples.

### 1.2 Motivation

The ability to transform photographs into artistic styles has applications in:
- **Digital Art Creation**: Enabling artists to explore new styles
- **Content Generation**: Creating stylized content for media
- **Data Augmentation**: Generating synthetic training data
- **Cultural Preservation**: Recreating artistic styles of historical painters

### 1.3 Objectives

1. Implement a complete CycleGAN architecture for Photo ↔ Monet translation
2. Train and evaluate the model on the Kaggle competition dataset
3. Conduct ablation studies to understand the impact of key hyperparameters
4. Analyze results qualitatively and quantitatively

---

## 2. Dataset Description

### 2.1 Overview

**Dataset**: Kaggle "I'm Something of a Painter Myself"
**Source**: https://www.kaggle.com/c/gan-getting-started

### 2.2 Statistics

| Domain | Images | Resolution | Format |
|--------|--------|------------|--------|
| Monet Paintings | ~300 | 256×256 | JPEG |
| Photographs | ~7,000 | 256×256 | JPEG |

### 2.3 Sample Images

![Dataset Samples](outputs/baseline/data_samples.png)
*Figure 1: Sample images from both domains. Top row: Monet paintings. Bottom row: Photographs.*

**[TBD: Insert actual data_samples.png after running notebook]**

### 2.4 Data Characteristics

- **Monet Domain**: Impressionist paintings with characteristic brushwork, soft colors, and emphasis on light
- **Photo Domain**: Diverse landscape and nature photographs with realistic textures and colors
- **Unpaired**: No correspondence between specific photos and paintings
- **Imbalanced**: Significantly more photos than Monet paintings

### 2.5 Preprocessing

- Resize to `image_size + 30` pixels
- Random crop to target `image_size` (256×256 for baseline)
- Random horizontal flip (50% probability)
- Normalize to [-1, 1] range

---

## 3. Model Architecture

### 3.1 Overview

CycleGAN consists of two generator-discriminator pairs:
- **G_A2B**: Translates photos to Monet style
- **G_B2A**: Translates Monet paintings to photo style
- **D_A**: Discriminates real vs. fake Monet paintings
- **D_B**: Discriminates real vs. fake photographs

### 3.2 Generator Architecture

We use a ResNet-based generator with the following structure:

```
Input (3×256×256)
    ↓
c7s1-64: 7×7 Conv, 64 filters, stride 1, InstanceNorm, ReLU
    ↓
d128: 3×3 Conv, 128 filters, stride 2, InstanceNorm, ReLU
    ↓
d256: 3×3 Conv, 256 filters, stride 2, InstanceNorm, ReLU
    ↓
R256 × 9: 9 Residual Blocks (256 filters each)
    ↓
u128: 3×3 TransConv, 128 filters, stride 2, InstanceNorm, ReLU
    ↓
u64: 3×3 TransConv, 64 filters, stride 2, InstanceNorm, ReLU
    ↓
c7s1-3: 7×7 Conv, 3 filters, stride 1, Tanh
    ↓
Output (3×256×256)
```

**Key Design Choices**:
- **Reflection Padding**: Reduces boundary artifacts
- **Instance Normalization**: Better for style transfer than BatchNorm
- **9 Residual Blocks**: Sufficient capacity for 256×256 images

**Parameters**: ~11.4M per generator

### 3.3 Discriminator Architecture

We use a PatchGAN discriminator with 70×70 receptive field:

```
Input (3×256×256)
    ↓
C64: 4×4 Conv, 64 filters, stride 2, LeakyReLU(0.2)
    ↓
C128: 4×4 Conv, 128 filters, stride 2, InstanceNorm, LeakyReLU(0.2)
    ↓
C256: 4×4 Conv, 256 filters, stride 2, InstanceNorm, LeakyReLU(0.2)
    ↓
C512: 4×4 Conv, 512 filters, stride 1, InstanceNorm, LeakyReLU(0.2)
    ↓
Output: 4×4 Conv, 1 filter, stride 1
    ↓
Output (1×30×30) patch predictions
```

**Key Design Choices**:
- **PatchGAN**: Classifies overlapping patches as real/fake
- **No InstanceNorm on first layer**: Standard practice
- **70×70 receptive field**: Good balance between local and global features

**Parameters**: ~2.8M per discriminator

### 3.4 Total Parameters

| Component | Parameters |
|-----------|------------|
| G_A2B | 11,378,179 |
| G_B2A | 11,378,179 |
| D_A | 2,764,737 |
| D_B | 2,764,737 |
| **Total** | **28,285,832** |

---

## 4. Loss Functions

### 4.1 Adversarial Loss (LSGAN)

We use Least Squares GAN loss for improved training stability:

$$\mathcal{L}_{GAN}(G, D, X, Y) = \mathbb{E}_{y \sim p_{data}(y)}[(D(y) - 1)^2] + \mathbb{E}_{x \sim p_{data}(x)}[D(G(x))^2]$$

For generators:
$$\mathcal{L}_{G} = \mathbb{E}_{x \sim p_{data}(x)}[(D(G(x)) - 1)^2]$$

### 4.2 Cycle Consistency Loss

Ensures that translating an image to the other domain and back produces the original:

$$\mathcal{L}_{cyc}(G, F) = \mathbb{E}_{x \sim p_{data}(x)}[\|F(G(x)) - x\|_1] + \mathbb{E}_{y \sim p_{data}(y)}[\|G(F(y)) - y\|_1]$$

Where:
- $G$: Photo → Monet generator
- $F$: Monet → Photo generator

### 4.3 Identity Loss (Optional)

Encourages generators to preserve input when given target domain images:

$$\mathcal{L}_{identity}(G, F) = \mathbb{E}_{y \sim p_{data}(y)}[\|G(y) - y\|_1] + \mathbb{E}_{x \sim p_{data}(x)}[\|F(x) - x\|_1]$$

This helps preserve color composition during translation.

### 4.4 Total Loss

$$\mathcal{L}_{total} = \mathcal{L}_{GAN}(G_{A2B}, D_B) + \mathcal{L}_{GAN}(G_{B2A}, D_A) + \lambda_{cyc} \cdot \mathcal{L}_{cyc} + \lambda_{idt} \cdot \mathcal{L}_{identity}$$

**Default weights**: $\lambda_{cyc} = 10$, $\lambda_{idt} = 5$

---

## 5. Training Procedure

### 5.1 Optimization

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Beta1 | 0.5 |
| Beta2 | 0.999 |
| Batch Size | 1 |
| Epochs | 200 |
| LR Decay Start | Epoch 100 |
| LR Decay | Linear to 0 |

### 5.2 Training Strategy

1. **Initialization**: Normal distribution (mean=0, std=0.02)
2. **Replay Buffer**: Store 50 generated images per domain
3. **Update Schedule**:
   - Update generators
   - Update D_A with real/fake (from buffer)
   - Update D_B with real/fake (from buffer)

### 5.3 Implementation Details

- **Mixed Precision**: Optional AMP for faster training
- **Checkpointing**: Save every 10 epochs
- **Sample Generation**: Every 5 epochs
- **Reproducibility**: Fixed seeds (42)

### 5.4 Compute Resources

- **Platform**: Kaggle GPU
- **GPU**: NVIDIA T4 (16GB) or P100 (16GB)
- **Training Time**: ~[TBD] hours for 200 epochs

---

## 6. Experimental Setup

### 6.1 Baseline Configuration

| Parameter | Value |
|-----------|-------|
| Image Size | 256×256 |
| λ_cycle | 10 |
| λ_identity | 5 (0.5 × λ_cycle) |
| Identity Loss | Enabled |
| Epochs | 200 |
| Batch Size | 1 |

### 6.2 Ablation Studies

#### A1: Cycle Consistency Weight

| Experiment | λ_cycle | Expected Effect |
|------------|---------|-----------------|
| cycle_5 | 5 | Weaker reconstruction, stronger style |
| cycle_10 (baseline) | 10 | Balanced |
| cycle_20 | 20 | Better reconstruction, weaker style |

#### A2: Identity Loss

| Experiment | Identity Loss | Expected Effect |
|------------|---------------|-----------------|
| identity_on (baseline) | Enabled | Better color preservation |
| identity_off | Disabled | Potential color shift |

#### A3: Image Size

| Experiment | Size | Expected Effect |
|------------|------|-----------------|
| size_128 | 128×128 | Faster, less detail |
| size_256 (baseline) | 256×256 | Better quality |

---

## 7. Results

### 7.1 Training Curves

![Training Curves](outputs/baseline/training_curves.png)
*Figure 2: Training loss curves over 200 epochs.*

**[TBD: Insert actual training_curves.png after training]**

### 7.2 Qualitative Results

#### Photo → Monet Translation

![Photo to Monet](outputs/baseline/samples/epoch_0200.png)
*Figure 3: Sample translations at epoch 200. Layout: Real Photo | Generated Monet | Reconstructed Photo | Real Monet | Generated Photo | Reconstructed Monet*

**[TBD: Insert actual sample images after training]**

#### Side-by-Side Comparison

![Comparison](outputs/baseline/comparison.png)
*Figure 4: Input photographs (top) and corresponding Monet-style outputs (bottom).*

**[TBD: Insert actual comparison after training]**

### 7.3 Quantitative Results

#### FID Scores

| Experiment | FID Score (↓) |
|------------|---------------|
| Baseline | **[TBD]** |
| cycle_5 | [TBD] |
| cycle_20 | [TBD] |
| no_identity | [TBD] |
| size_128 | [TBD] |

*Lower FID is better. Scores < 50 indicate good quality.*

### 7.4 Ablation Study Results

#### A1: Effect of λ_cycle

| λ_cycle | FID | Observations |
|---------|-----|--------------|
| 5 | [TBD] | [TBD] |
| 10 | [TBD] | [TBD] |
| 20 | [TBD] | [TBD] |

**[TBD: Add qualitative observations after experiments]**

#### A2: Effect of Identity Loss

| Identity Loss | FID | Color Preservation |
|---------------|-----|-------------------|
| Enabled | [TBD] | [TBD] |
| Disabled | [TBD] | [TBD] |

#### A3: Effect of Image Size

| Size | FID | Training Time | Memory |
|------|-----|---------------|--------|
| 128 | [TBD] | [TBD] | [TBD] |
| 256 | [TBD] | [TBD] | [TBD] |

---

## 8. Analysis & Discussion

### 8.1 Key Findings

1. **[TBD: Finding 1]**
2. **[TBD: Finding 2]**
3. **[TBD: Finding 3]**

### 8.2 Success Cases

**[TBD: Describe images where the model performs well]**

- Landscape scenes with natural elements
- Images with clear sky and water
- Scenes with good lighting

### 8.3 Failure Cases

**[TBD: Describe challenging cases]**

- Images with complex textures
- Night scenes or low lighting
- Images with many small objects

### 8.4 Comparison to Original Paper

| Metric | Original Paper | Our Implementation |
|--------|---------------|-------------------|
| FID | ~76 (horse2zebra) | [TBD] |
| Architecture | Same | Same |
| Training | Same | Same |

---

## 9. Limitations

### 9.1 Technical Limitations

1. **Single GPU Training**: Limited batch size to 1
2. **Fixed Resolution**: 256×256 only (higher requires more memory)
3. **Training Time**: ~[TBD] hours for full training

### 9.2 Model Limitations

1. **Mode Collapse**: Generator may produce limited variety
2. **Geometric Changes**: CycleGAN struggles with shape changes
3. **Color Drift**: Can occur without identity loss

### 9.3 Dataset Limitations

1. **Domain Imbalance**: Many more photos than Monet paintings
2. **Limited Monet Variety**: Only ~300 paintings
3. **Style Specificity**: Model learns Monet style, not general impressionism

---

## 10. Future Work

### 10.1 Architecture Improvements

- [ ] Attention mechanisms (Self-Attention GAN)
- [ ] Progressive growing for higher resolutions
- [ ] Multi-scale discriminators

### 10.2 Training Improvements

- [ ] Contrastive learning (CUT, FastCUT)
- [ ] Perceptual loss with VGG features
- [ ] Spectral normalization

### 10.3 Applications

- [ ] Extend to other artists (Van Gogh, Picasso)
- [ ] Video style transfer
- [ ] Interactive real-time translation

---

## 11. Conclusion

This project implemented CycleGAN for unpaired image-to-image translation between photographs and Monet-style paintings. Our key contributions include:

1. **Complete Implementation**: End-to-end training pipeline with checkpointing, logging, and evaluation
2. **Reproducibility**: Fixed seeds, saved configs, and deterministic settings
3. **Ablation Studies**: Systematic analysis of λ_cycle, identity loss, and image size

The baseline model achieves a FID score of **[TBD]**, demonstrating effective style transfer. Ablation studies reveal that **[TBD: key insight]**.

---

## References

1. Zhu, J.Y., Park, T., Isola, P., & Efros, A.A. (2017). Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks. *ICCV*.

2. Mao, X., Li, Q., Xie, H., Lau, R.Y., Wang, Z., & Paul Smolley, S. (2017). Least Squares Generative Adversarial Networks. *ICCV*.

3. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. *NeurIPS*.

4. Isola, P., Zhu, J.Y., Zhou, T., & Efros, A.A. (2017). Image-to-Image Translation with Conditional Adversarial Networks. *CVPR*.

---

## Appendix

### A. Full Hyperparameters

```yaml
data_dir: /kaggle/input/gan-getting-started
output_dir: outputs
run_name: baseline
image_size: 256
ngf: 64
ndf: 64
n_residual: 9
epochs: 200
batch_size: 1
lr: 0.0002
beta1: 0.5
beta2: 0.999
lr_decay_start: 100
lambda_cycle: 10.0
lambda_identity: 0.5
use_identity: true
seed: 42
buffer_size: 50
```

### B. Additional Sample Images

**[TBD: Include additional results here]**

### C. Training Logs

**[TBD: Include relevant training log excerpts]**
