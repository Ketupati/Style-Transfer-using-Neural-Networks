# 🎨 Neural Style Transfer with Adaptive Instance Normalization and Gram Matrix Loss

## Abstract
Neural Style Transfer (NST) seeks to generate an output image that combines the **content of one image** with the **artistic style of another**. The original optimization-based framework introduced by Gatys et al. achieved impressive results but was computationally expensive. To enable faster inference, **Adaptive Instance Normalization (AdaIN)** was proposed, allowing **real-time arbitrary style transfer** by aligning channel-wise feature statistics. However, AdaIN alone often leads to oversimplified textures. In this project, we propose a modification to AdaIN by integrating a **Gram Matrix–based style loss** to improve **texture consistency, brush stroke fidelity, and overall artistic quality**.

---

## Introduction
NST has become an important research area in **computer vision and image generation**, with applications in digital art, AR/VR, and creative industries. The baseline AdaIN framework effectively transfers styles but sometimes fails to capture complex artistic patterns. **Gram Matrices**, which model correlations between feature maps, offer a solution to better preserve **textures and style richness**.  

Our project combines these ideas to create a **robust, real-time style transfer framework**.

---

## Methodology

The system consists of three major components: an **encoder**, an **AdaIN transformation layer**, and a **decoder**.

1. **Encoder:** A pretrained **VGG-19** network extracts content and style features up to layer `relu4_1`.  
2. **AdaIN Layer:** Adjusts the mean and variance of content features to match those of the style features.  

   $$
   t = \text{AdaIN}(f(c), f(s))
   $$

   $$
   T(c, s) = g(t)
   $$

   where:
   - $f$ = encoder  
   - $g$ = decoder  
   - $c$ = content image  
   - $s$ = style image  

3. **Decoder:** Reconstructs the stylized image from transformed features.

---

### Loss Functions

- **Content Loss**

L_content(p, x, l) = (1 / (2 * N_l * M_l)) * Σ (F_l(x) - F_l(p))²

Where:
   p : content image
   x : generated image
   F_l(.) : feature map at layer l
   N_l : Number of filters
   M_l : Feature map size (Width * Height)

- **Style Loss (with Gram Matrix)**  

  The Gram Matrix is defined as:

   G_l(F) = F_l(F) * F_l(F)ᵀ

  Style loss is then computed as:

L_style(a, x) = Σ_l w_l * (1 / (4 * N_l² * M_l²)) * Σ (G_l(x) - G_l(a))²

Where : 
   a : styke image
   w_l : weight for layer l
   G_l(.) : Gram matrix of feature maps at layer l
   N_l : Number of filters
   M_l : Feature map size (Width * Height)

- **Total Loss**

L_tv(x) = Σ_i Σ_j ( (x_{i, j+1} - x_{i, j})² + (x_{i+1, j} - x_{i, j})² )

Optimization Objective:
L_total(x) = α * L_content + β * L_style + γ * L_tv

Where:
   α : content weight
   β : style weight
   γ : total variation weight
---

## Experimental Setup

- **Dataset:**  
  - Content: 1,019 images from **ImageNet**  
  - Style: Curated artistic paintings and textures  

- **Training Configuration:**  
  - Iterations: 10,000  
  - Optimizer: Adam  
  - Batch size: 8  
  - Final Loss: **0.7213**  

- **Environment:** GPU-enabled setup (Google Colab / CUDA).  

---

## Results

- **Baseline AdaIN:** Achieves real-time performance but produces less detailed textures.  
- **AdaIN + Gram Loss (Our Method):**
  - Preserves content structure more faithfully.  
  - Enhances brush stroke detail and artistic texture.  
  - Produces visually richer stylizations.  

📌 Example results can be found in the `/results/` folder:  
- Input content image  
- Input style image  
- Stylized output  

---

## Limitations
- Limited generalization to highly complex or diverse style images.  
- Dependency on **pretrained CNNs (VGG-19)** restricts flexibility.  
- Could benefit from **larger training datasets** and **longer training schedules**.  

---

## Conclusion
This project demonstrates an extension of AdaIN for **real-time neural style transfer** by adding a **Gram Matrix–based style loss**. The approach achieves better **texture fidelity, consistency, and artistic realism** compared to baseline AdaIN.  

**Future Work:**  
- Investigating **GAN-based style transfer** for richer artistic representation.  
- Extending the method to **video style transfer** with temporal consistency.  
- Exploring lightweight architectures for **mobile deployment**.  

---

## Repository Structure
├── data/ # Content + style images
├── models/ # Saved model checkpoints
├── src/ # Training + inference scripts
├── results/ # Generated stylized images
├── report/ # This report
└── README.md
