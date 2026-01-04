# CycleGAN: Photo ↔ Monet
## Presentation Slides Outline

**Duration**: 10-15 minutes
**Slides**: 12

---

## Slide 1: Title

**Unpaired Image-to-Image Translation with CycleGAN**
*Photo ↔ Monet Style Transfer*

- Your Name
- Course Name
- Date

**Visual**: Split image showing Photo → Monet transformation

---

## Slide 2: Problem & Motivation

**The Challenge**
- Traditional image translation requires paired data
- Paired artistic data is impossible to obtain
- "What would this photo look like as a Monet painting?"

**Why This Matters**
- Digital art creation
- Content generation
- Data augmentation
- Cultural preservation

**Visual**: Examples of paired vs. unpaired data

---

## Slide 3: Dataset Overview

**Kaggle "I'm Something of a Painter Myself"**

| Domain | Count | Description |
|--------|-------|-------------|
| Monet | ~300 | Impressionist paintings |
| Photos | ~7,000 | Landscape photographs |

**Key Characteristics**
- Unpaired (no correspondence)
- 256×256 resolution
- Imbalanced domains

**Visual**: Grid of sample images from both domains

---

## Slide 4: CycleGAN Architecture

**Two Translation Directions**

```
Photo ─────► G_A2B ─────► Monet
                            │
Monet ◄───── G_B2A ◄───────┘
```

**Key Components**
- 2 Generators (ResNet-based, 11.4M params each)
- 2 Discriminators (PatchGAN 70×70, 2.8M params each)
- Total: ~28M parameters

**Visual**: Architecture diagram

---

## Slide 5: Generator Design

**ResNet Generator**

```
Input → Encoder → 9 Residual Blocks → Decoder → Output
```

**Key Design Choices**
- Reflection padding (reduces artifacts)
- Instance normalization (better for style)
- 9 residual blocks (sufficient capacity)

**Visual**: Detailed generator architecture diagram

---

## Slide 6: Loss Functions

**Three Loss Components**

1. **Adversarial Loss (LSGAN)**
   - Trains generators to fool discriminators
   - MSE-based for stability

2. **Cycle Consistency Loss**
   - Photo → Monet → Photo ≈ Photo
   - Ensures meaningful translations

3. **Identity Loss**
   - Monet → G_A2B → Monet ≈ Monet
   - Preserves colors

**Visual**: Diagram showing cycle consistency

---

## Slide 7: Training Details

**Configuration**

| Parameter | Value |
|-----------|-------|
| Epochs | 200 |
| Batch Size | 1 |
| Learning Rate | 0.0002 |
| λ_cycle | 10 |
| λ_identity | 5 |

**Training Strategy**
- Linear LR decay after epoch 100
- Replay buffer (50 images)
- Mixed precision (optional)

**Visual**: Training curve plots

---

## Slide 8: Results - Qualitative

**Photo → Monet Translations**

[Insert sample grid here]

**Observations**
- [TBD: Key observation 1]
- [TBD: Key observation 2]
- [TBD: Key observation 3]

**Visual**: Large grid showing Input → Output pairs

---

## Slide 9: Results - Quantitative

**FID Scores (Lower is Better)**

| Experiment | FID Score |
|------------|-----------|
| Baseline | **[TBD]** |
| λ_cycle = 5 | [TBD] |
| λ_cycle = 20 | [TBD] |
| No Identity | [TBD] |
| 128×128 | [TBD] |

**Interpretation**
- FID < 50: Excellent
- FID 50-100: Good
- FID > 100: Moderate

**Visual**: Bar chart comparing FID scores

---

## Slide 10: Ablation Studies

**What We Learned**

**A1: Cycle Loss Weight**
- Higher λ_cycle → Better reconstruction, weaker style
- Lower λ_cycle → Stronger style, potential artifacts

**A2: Identity Loss**
- With identity → Better color preservation
- Without identity → Potential color shift

**A3: Image Size**
- 256×256 → More detail, slower
- 128×128 → Faster, less detail

**Visual**: Side-by-side comparisons for each ablation

---

## Slide 11: Limitations & Future Work

**Current Limitations**
- Single GPU training (batch size 1)
- Fixed 256×256 resolution
- Limited to Monet style only
- Mode collapse risk

**Future Directions**
- Attention mechanisms
- Higher resolution support
- Multi-artist training
- Video style transfer
- Real-time translation

**Visual**: Examples of failure cases

---

## Slide 12: Conclusion

**Summary**
1. Implemented complete CycleGAN pipeline
2. Achieved FID score of [TBD]
3. Ablation studies reveal [key insight]

**Key Takeaways**
- Unpaired translation is possible with cycle consistency
- Identity loss helps preserve colors
- λ_cycle controls reconstruction vs. style trade-off

**Demo**
[Optional: Live demo or video of translations]

**Questions?**

---

## Speaker Notes

### Slide 1 (30 sec)
- Introduce yourself and the project
- Hook: "Can we teach a computer to paint like Monet?"

### Slide 2 (1 min)
- Explain the paired data problem
- Emphasize why this is challenging

### Slide 3 (1 min)
- Briefly describe the dataset
- Note the imbalance between domains

### Slide 4 (1.5 min)
- High-level architecture overview
- Explain the two-direction translation

### Slide 5 (1 min)
- Dive deeper into generator architecture
- Explain key design choices

### Slide 6 (1.5 min)
- Explain each loss function
- Emphasize cycle consistency as key innovation

### Slide 7 (1 min)
- Training hyperparameters
- Mention computational requirements

### Slide 8 (1.5 min)
- Show and discuss qualitative results
- Point out successes and failures

### Slide 9 (1 min)
- Present FID scores
- Compare experiments

### Slide 10 (1.5 min)
- Discuss ablation study findings
- What did we learn?

### Slide 11 (1 min)
- Acknowledge limitations
- Suggest future improvements

### Slide 12 (1 min)
- Summarize key points
- Open for questions

---

## Visual Assets Needed

1. **Title Slide**: Photo → Monet split image
2. **Slide 3**: Data samples grid (4×2)
3. **Slide 4**: Architecture diagram
4. **Slide 5**: Generator detailed diagram
5. **Slide 6**: Cycle consistency diagram
6. **Slide 7**: Training curves plot
7. **Slide 8**: Sample results grid (6×2)
8. **Slide 9**: FID comparison bar chart
9. **Slide 10**: Ablation comparison images
10. **Slide 11**: Failure case examples

---

## Backup Slides

### B1: Discriminator Architecture Details
- PatchGAN structure
- 70×70 receptive field explanation

### B2: LSGAN vs. Vanilla GAN
- Why MSE loss is more stable
- Gradient behavior comparison

### B3: Implementation Details
- Code structure
- Training pipeline
- Reproducibility measures

### B4: Additional Results
- More sample translations
- Different epochs comparison
- B→A direction results
