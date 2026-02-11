# Task 1: Universal Adversarial Perturbations (UAP) on CIFAR-100

## Task Summary
We implemented the **Universal Adversarial Perturbation (UAP)** algorithm proposed by **Moosavi-Dezfooli et al. (2017)** to compute a *single* image-agnostic perturbation vector **v** that causes a trained classifier to misclassify a large fraction of inputs.

**Dataset:** CIFAR-100 (50k train, 10k test)
**Model:** ResNet-18 trained on CIFAR-100 (trained from scratch in our run; checkpoint saving enabled)

---

## 1. Implementation Details (UAP Algorithm)

### 1.1 Model and Preprocessing
- We used a **ResNet-18** modified for CIFAR (3×3 conv1, no maxpool) and final FC layer adjusted for **100 classes**.
- CIFAR-100 standard normalization was applied (mean/std), and we ensured **deterministic transforms** (no random crop/flip) when building the subset used to compute UAP.   

### 1.2 Training the “pre-trained on CIFAR-100” model
Since no CIFAR-100 checkpoint was loaded, we trained the ResNet-18 for **20 epochs** and saved it as `resnet18_cifar100.pth`.   
- Final observed test accuracy after training: **~56%** (epoch 20).

### 1.3 Universal Perturbation Computation (Moosavi-Dezfooli iterative procedure)
We computed a universal perturbation vector **v** via repeated passes over a **subset of 1000 training images**:
- Initialize: **v = 0**
- For each image x in subset:
  - If the model’s prediction on **x+v** is still the same as on x, we compute an *additional minimal perturbation* $Δv$ that fools **(x+v)** using **DeepFool**
  - Update: $v ← v + Δv$
  - Project v back to the allowed norm ball

This matches the UAP structure: *accumulate small per-image “corrections” into a single universal vector.*

### 1.4 Inner Attack Used: DeepFool (Untargeted)
We implemented **DeepFool** as the inner routine to compute a small perturbation that crosses the nearest decision boundary for a given input (we used a top-k approximation via `deepfool_num_classes=10` for speed).

### 1.5 Norm constraint used ($L∞ / L2$)
✅ **We used the L∞ constraint.**  
- Parameter: `p="inf"`
- Magnitude bound: `xi=10/255` (specified in pixel scale, then converted internally to normalized space per-channel via std scaling)   

---

## 2. Evaluation Results (Required Metrics)

### 2.1 Subset Fooling Rate during UAP construction
Subset size used: **1000 train images**  

Observed subset fooling rates across passes:
- Pass 1: **66.90%**
- Pass 2: **71.20%**
- Pass 3: **75.60%**
- Pass 4: **72.60%**
- Pass 5: **70.40%**
- Pass 6: **79.40%**
- Pass 7: **73.30%**
- Pass 8: **80.00%**  

> Note: The fooling rate is not strictly monotonic across passes because the algorithm accumulates updates and then projects v back into the allowed L∞ ball; projection can “truncate” some useful directions and trade off fooling across samples.

### 2.2 Fooling Rate on the Entire CIFAR-100 Test Set
We applied the final universal perturbation **v** to all CIFAR-100 test images and measured the percentage where the **predicted label changed**.

> **Test Fooling Rate = 79.34%**  

This is the main metric requested in the assignment.

---

## 3. Visualization of the perturbation v
We visualized v using a **contrast-stretched** visualization:
- Convert v from normalized space back towards pixel space (approx) using std scaling
- Stretch min→max to [0,1] for visibility

This is implemented in `show_uap(v)` and displayed as: *"Universal perturbation v (contrast-stretched)"*.  

### Does v look random noise or structured?
Even though v is high-frequency and visually “noise-like”, the fact that it attains a high fooling rate indicates it is **not arbitrary i.i.d. random noise**: it contains directions that align with decision boundary geometry. In typical UAP runs, the visualization often shows:
- weak but consistent color bias / texture-like patterns
- repeated high-frequency structures
which suggests **structured directions** that exploit the model’s learned feature sensitivities rather than pure randomness.

(Our visualization method is explicitly contrast-stretched to reveal such faint structure.)  

---

# 3.3 Analysis & Intuition — Questions and Answers

## Q1. Geometric Intuition
**Why does a single vector fool the majority of images? Explain using “shared subspaces” of decision boundaries. How does dimensionality contribute?**

### Answer
A universal perturbation exists because many natural images (from the dataset distribution) tend to lie near regions where the classifier’s decision boundaries have **correlated geometry**.

1. **Shared subspaces of boundary normals**
   - For a classifier, each image x has a nearby decision boundary.
   - The direction that crosses the boundary locally is related to a boundary normal (gradient-like direction).
   - Across many images, these normals are *not random*: they often concentrate in a **low-dimensional subspace** (shared directions), because the model uses similar features (edges/textures/shapes) across classes.
   - UAP works by accumulating small “boundary-crossing” corrections (Δv) across many samples, gradually aligning v with these shared subspace directions.

2. **High dimensionality makes “good universal directions” more likely**
   - CIFAR images live in a high-dimensional input space (32×32×3 = 3072 dims).
   - In high dimensions, there are many directions and it becomes easier for there to exist a vector that has a non-trivial projection onto *many* boundary normals simultaneously.
   - Intuitively: if many boundaries are “tilted similarly” in a shared subspace, then one vector v can push many points across their nearest boundary at once.

So a single v fools many samples because **decision boundaries around natural images are geometrically aligned**, and high dimensionality + shared features creates universal “weak spots”.

---

## Q2. Vulnerability Exploited
**How does the geometry exploited by UAP differ from that exploited by FGSM/PGD?**

### Answer
UAP and FGSM/PGD both exploit the fact that small input changes can cross a decision boundary, but they differ in *what geometry they target*:

1. **FGSM/PGD (Per-image attacks): local geometry**
   - FGSM uses the gradient of loss wrt **that specific image**, taking one step to increase loss.
   - PGD repeats this with projection steps, finding a strong adversarial point **near that image**.
   - So FGSM/PGD are tailored to each input: they exploit **local boundary geometry around x**.

2. **UAP (Universal attack): global / dataset-level geometry**
   - UAP is not optimized for a single image; it tries to find a direction that crosses boundaries for **many images**.
   - It exploits **global alignment**: the shared subspace structure of many local boundaries across the data distribution.
   - This is why UAP uses an iterative process over many samples and accumulates perturbations, instead of optimizing one x at a time.

In short:
- **FGSM/PGD:** “For this x, what direction crosses the boundary fastest?”
- **UAP:** “What single direction crosses boundaries for as many x as possible?”

---

## Q3. Transferability
**Which is more transferable to a completely different model architecture: Universal vs Per-Image? Justify.**

### Answer (hypothesis)
A **universal perturbation** is often **more transferable** across architectures than a purely per-image perturbation, *especially when the universal perturbation is computed over many samples*.

**Justification**
1. **UAP captures dataset-level weaknesses**
   - Different architectures trained on the same dataset often learn overlapping features (edges/textures) and can share similar decision boundary trends in input space.
   - UAP aligns with these shared “global” directions and can therefore generalize across models.

2. **Per-image attacks can overfit to a model’s local quirks**
   - FGSM/PGD are optimized very specifically for an input x *and* a model’s exact gradient field.
   - When you switch architecture, the fine local gradient direction can change, reducing transferability.

**Important nuance**
- Strong PGD (multi-step) is excellent against the same model (white-box strength), but universal perturbations may better exploit shared representation biases across models, so they can be more transferable in cross-model settings.

---

## Reproducibility Notes (for appendix)
- Subset size: **1000 training images**  
- Norm constraint: **L∞**, **ξ = 10/255**  
- Inner attack: **DeepFool** with `num_classes=10`, `max_iter=30` (during UAP run)  
- Final metric: **Test fooling rate = 79.34%**  
- Saved artifact: `uap_v.pt`  

---

# Task 2: Paper Distillation

Link to Video Presentation: https://drive.google.com/file/d/1Z2deE-qxdJ14PHso8jXHrR2yOQKRvpQg/view?usp=sharing