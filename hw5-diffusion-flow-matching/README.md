# HW5: 2D diffusion and flow matching

DDPM, DDIM, flow matching and classifier-free guidance implemented on a toy 2D dataset, comparing how each sampler behaves and why they react differently to strong guidance.

## Problem and objective

On the eight-Gaussians dataset, implement:

- DDPM training with noise prediction, and ancestral sampling
- RePaint inpainting
- DDIM sampling with fewer steps
- flow matching with an Euler sampler
- class-conditional generation with classifier-free guidance (CFG)

Then compare the samples and trajectories of each method and explain the failure modes under strong guidance.

## Approach

- **Data:** 8,192 points drawn from eight Gaussians on a circle of radius 2 (standard deviation 0.08), with one class label per Gaussian.
- **Models:** small MLPs with a time embedding (hidden size 128, time embedding size 32), trained with Adam at learning rate 1e-3, batch size 512, for 10,000 steps.
- **DDPM:** 100 timesteps with a linear beta schedule from 1e-4 to 2e-2. The model is trained with MSE on the predicted noise and sampled ancestrally.
- **RePaint:** the first coordinate is clamped to x = 0. At each reverse step, the known dimension is replaced with a forward-noised copy of the observed value.
- **DDIM:** the same trained network, sampled deterministically in 10 steps.
- **Flow matching:** a velocity field learned on straight-line paths from noise to data, integrated with 10 Euler steps.
- **CFG:** class-conditioned DDPM and flow models (class embedding size 16) trained with label dropout p_uncond = 0.2. They are sampled with DDPM, DDIM and flow at guidance scales w = 0, 1, 3 and 7.

## Results

- **DDPM:**
  - The loss drops within about 500 steps, then plateaus around 0.45 to 0.55.
  - The samples recover all eight modes at the right positions, through long, noisy trajectories.
- **RePaint:** conditioning on x = 0 gives samples at the two compatible modes, near y = 2 and y = -2.
- **DDIM:** in 10 steps, DDIM still recovers the eight modes. The clusters are slightly looser and some points fall between modes. Trajectories are smooth and deterministic.
- **Flow matching:**
  - The loss converges to about 1.7 to 2.0.
  - The samples recover the circle but put more mass between modes.
  - Trajectories are short and nearly straight.
- **CFG:**
  - Class structure appears at w = 1 and sharpens at w = 3.
  - At w = 7, DDPM stays closest to the modes and DDIM holds up reasonably. Flow matching pushes samples far from the modes, and some modes nearly vanish.
- **Explanation:**
  - Diffusion's intermediate states follow the same noising process seen in training.
  - Strong guidance amplifies the flow velocity directly and pushes trajectories into regions the model never saw in training. Plots of the training-input distributions illustrate this.

Figures and full discussion: [report.pdf](report.pdf).

## Files

- [diffusion_2d.ipynb](diffusion_2d.ipynb): all five parts and the CFG analysis, with plots
- [report.pdf](report.pdf): submitted report

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
jupyter notebook hw5-diffusion-flow-matching/diffusion_2d.ipynb
```

No download is needed. The notebook runs on a CPU, and a GPU is used when available.
