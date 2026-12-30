# Training-Free Image Restoration & Overlapping Particle Counting

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Tests](https://img.shields.io/badge/Tests-CI%20Automated-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A reproducible, training-free classical computer vision pipeline with automated verification tests, addressing two core inverse and quantitative imaging tasks:

1. **Calibration-Guided Non-Blind Deconvolution & Vessel Enhancement** (`restoration_pipeline.py`): Anisotropic 2D Gaussian Point Spread Function (PSF) estimation from a known calibration crosshair, followed by Wiener-initialized Total-Variation regularized Richardson–Lucy (TV-RL) deconvolution and Frangi-guided vascular structure enhancement.
2. **Adaptive Instance Segmentation & Overlap-Aware Particle Counting** (`particle_counting.py`): Positive-offset Otsu thresholding, morphological purification, distance-transform watershed separation, and equivalent-circle collision screening to distinguish total instances (`Num1`) from isolated non-overlapping instances (`Num2`).

---

## Visual Highlights

### 1. Vascular Image Restoration & PSF Estimation

![Restoration Results](assets/result_restoration.png)


*Progressive restoration from blurred grayscale input to Wiener-initialized TV-RL deconvolution, background flattening, line top-hat enhancement, and final output. Estimated anisotropic Gaussian PSF: σx = 3.00, σy = 3.00 (21 × 21 kernel).*

### 2. Overlapping Particle Segmentation & Counting

![Counting Results](assets/result_counting.png)


*Instance separation on cluttered particles via distance-transform watershed and equivalent-circle collision screening, accurately reporting **Total Count (`Num1 = 48`)** and **Non-Overlapping Count (`Num2 = 28`)**.*

---

## Methodology

### Module 1: PSF Estimation, TV-RL Deconvolution & Vessel Enhancement

```mermaid
flowchart LR
    A["Blurred Grayscale Input"] --> B["Bottom-Right ROI & NCC Template Matching"]
    B --> C["Two-Stage Grid Search (Anisotropic 2D Gaussian PSF)"]
    A --> D["NLM Pre-Denoising & Edge Tapering"]
    C --> E["Wiener Deconvolution Initialization"]
    D --> E
    E --> F["TV-Regularized Richardson-Lucy (Chambolle TV)"]
    F --> G["Multi-Scale Frangi Vesselness Masks"]
    G --> H["Background Flattening + Gabor & Line Top-Hat"]
    H --> I["Hole Repair, Guided Filter & Tone Adjustment"]
    I --> J["Final Enhanced Image"]
```
<img width="421" height="66" alt="image" src="https://github.com/user-attachments/assets/0a64d8cc-dc29-4c10-bf48-9a5c4e9f022a" />

Under the linear, spatially invariant degradation model $g(x, y) = (h * f)(x, y) + n(x, y)$:

- **Sub-Pixel Crosshair Localization**: Crops the bottom-right calibration ROI (`ROI_SIZE`), upsamples (`TM_SCALE`), and locates the crosshair center $(c_x, c_y)$ via Normalized Cross-Correlation (`cv2.TM_CCOEFF_NORMED`).
- **Two-Stage Anisotropic PSF Estimation**: Parameterizes $h(x, y)$ as a normalized 2D anisotropic Gaussian with parameters $(\sigma_x, \sigma_y)$ and performs a coarse-to-fine grid search minimizing linearly aligned MSE:
  $$\text{MSE}(\sigma_x, \sigma_y) = \frac{1}{N} \left\| p - (a\hat{p} + b) \right\|_2^2, \quad \hat{p}(\sigma_x, \sigma_y) = s * h(\sigma_x, \sigma_y)$$
- **Regularized Non-Blind Deconvolution**: Applies Non-Local Means (NLM) pre-denoising and edge tapering, initializes via frequency-domain Wiener filtering:
  $$\hat{F}(\omega) = \frac{H^*(\omega)}{|H(\omega)|^2 + K} G(\omega)$$
  and refines with multiplicative Richardson–Lucy updates regularized periodically by Chambolle Total Variation denoising with ratio clipping (`RL_MAX_RATIO`) to suppress ringing and noise amplification.

- **Structure-Selective Vascular Enhancement**: Computes fine- and full-scale Frangi vesselness soft masks ($w \in [0, 1]$) to constrain enhancement to tubular structures—combining vessel-weighted morphological background flattening, multi-directional Gabor and multi-angle line top-hat filtering, pepper/hole repair, guided-filter background suppression, and edge-restricted sharpening with CLAHE and Gamma correction.

### Module 2: Adaptive Segmentation & Equivalent-Circle Counting

![Counting Pipeline](assets/pipeline_counting.png)

- **Preprocessing & Positive-Offset Otsu Binarization**: Converts to grayscale with optional CLAHE (`clahe_clip`) and Gaussian smoothing (`blur_ksize`), then applies $T = \min(255, T_{\text{otsu}} + \Delta)$ (`otsu_offset`) with automatic foreground/background polarity correction to suppress false bridging caused by background textures.
- **Morphological Cleaning & Watershed Separation**: Applies elliptical opening/closing (`k_small`, `open_iter`, `close_iter`), computes the normalized Euclidean distance transform $D_n$, thresholds sure-foreground seeds ($D_n(x) > \tau$, `dist_ratio`), and runs `cv2.watershed()` to extract all particle instances (`Num1`).
- **Non-Overlapping Screening (`nonoverlap_by_circle`)**: Approximates each instance $\ell$ of area $A_\ell$ by its equivalent-circle radius $r_\ell = \sqrt{A_\ell / \pi}$ and flags pairs $(i, j)$ as overlapping when:
  $$d_{ij} = \sqrt{(c_{x,i} - c_{x,j})^2 + (c_{y,i} - c_{y,j})^2} < \alpha (r_i + r_j)$$
  controlled by `overlap_alpha` ($\alpha$), yielding the isolated particle subset (`Num2`).

---

## Repository Structure

```text
.
├── .github/workflows/       # Automated CI validation workflows
├── assets/                  # Pipeline diagrams and result comparisons for documentation
├── data/                    # Input test images
├── outputs/                 # Generated restoration and counting visualizations
├── tests/                   # Reproducible unit & regression tests
├── image_io.py              # Image loading, normalization, and I/O utilities
├── restoration_pipeline.py  # Module 1: PSF estimation, TV-RL deconvolution & vessel enhancement
├── particle_counting.py     # Module 2: Adaptive Otsu, watershed & non-overlap counting
├── requirements.txt         # Direct Python dependencies
├── requirements.lock        # Pinned environment for exact reproducibility
└── LICENSE
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/tanmingye/psf-deconvolution-and-particle-counting.git
cd psf-deconvolution-and-particle-counting

# 2. Install dependencies (use requirements.lock for exact pinned versions)
pip install -r requirements.txt

# 3. Run Module 1 (PSF estimation, TV-RL deconvolution & vessel enhancement)
python restoration_pipeline.py

# 4. Run Module 2 (Overlapping particle segmentation & counting)
python particle_counting.py

# 5. Run reproducible test suite
python -m unittest discover -s tests -v

```

---

## Summary of Results

| Module                | Method                                                                | Verified Result                                                                                              |
|:--------------------- |:--------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------ |
| **Image Restoration** | Two-stage Anisotropic PSF + Wiener + TV-RL + Frangi Enhancement       | Estimated PSF: $\sigma_x = 3.00,\ \sigma_y = 3.00,\ k = 21$; sharp vessel continuity with suppressed ringing |
| **Particle Counting** | Offset-Otsu + Distance Transform + Watershed + Equivalent-Circle Rule | Total Count `Num1` = **48**, Non-Overlapping Count `Num2` = **28**                                           |

---

## Limitations & Future Work

- **Spatially Varying Blur**: Extending the single-kernel spatially invariant assumption to patch-wise or spatially varying PSF estimation to handle optical field curvature.
- **Automated Hyperparameter Tuning**: Replacing manual thresholds (`otsu_offset`, `dist_ratio`, `overlap_alpha`) with no-reference sharpness or counting-consistency optimization.
- **Refined Geometry Screening**: Generalizing the equivalent-circle collision rule to ellipse fitting or direct contour-distance metrics for strongly deformed targets.

---

## References

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 3rd ed., Prentice Hall, 2008.
2. M. Bertero and P. Boccacci, *Introduction to Inverse Problems in Imaging*, IOP Publishing, 1998.
3. L. I. Rudin, S. Osher, and E. Fatemi, "Nonlinear total variation based noise removal algorithms," *Physica D*, vol. 60, no. 1–4, pp. 259–268, 1992.
4. N. Dey et al., "Richardson–Lucy algorithm with total variation regularization for 3D confocal microscope deconvolution," *Microscopy Research and Technique*, vol. 69, no. 4, pp. 260–266, 2006.
5. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
6. L. Vincent and P. Soille, "Watersheds in digital spaces: an efficient algorithm based on immersion simulations," *IEEE TPAMI*, vol. 13, no. 6, pp. 583–598, 1991.

---

## Acknowledgments

Originally developed as a collaborative computer vision project and subsequently refactored into a standalone, reproducible pipeline with automated testing.
