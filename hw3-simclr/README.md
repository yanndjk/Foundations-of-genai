# HW3: Self-supervised contrastive learning with SimCLR

SimCLR pretraining of a ResNet-18 on CIFAR-100 without labels, then fine-tuning for classification and comparison with a supervised baseline trained from scratch.

## Problem and objective

Train a fully supervised baseline on CIFAR-100. Implement the SimCLR components: paired augmentations, the encoder with a projection head, and the contrastive (InfoNCE) loss. Pretrain the encoder without labels, fine-tune it on classification, and check whether pretraining helps.

## Approach

- **Supervised baseline:**
  - ResNet-18 trained from scratch with AutoAugment (CIFAR-10 policy)
  - Adam, learning rate 1e-4, weight decay 1e-5, batch size 128
  - 20 epochs, then 10 epochs to limit overfitting
- **SimCLR:**
  - **Views:** two augmented views of each image, using random horizontal flip, random resized crop, colour jitter (p = 0.8), random grayscale (p = 0.2) and Gaussian blur.
  - **Model:** a ResNet-18 encoder with a 2-layer MLP projection head (512 to 128).
  - **Loss:** the NT-Xent / InfoNCE loss with temperature 0.5 on L2-normalized projections.
  - **Pretraining:** batch size 256, learning rate 1e-3, run for 10 and for 20 epochs.
- **Fine-tuning:** a linear classifier on top of the pretrained encoder, with all weights trained for 20 epochs on CIFAR-100 (learning rate 1e-4, batch size 128).

## Results

Final epoch on CIFAR-100, from the training logs in the report annex and the notebook:

| Setup | Train acc | Test loss | Test acc |
|---|---|---|---|
| Supervised from scratch, 20 epochs | 0.561 | 2.515 | 0.394 |
| Supervised from scratch, 10 epochs | 0.359 | 2.564 | 0.355 |
| SimCLR pretrained 10 epochs, then fine-tuned 20 epochs | 0.484 | 2.343 | 0.413 |
| SimCLR pretrained 20 epochs, then fine-tuned 20 epochs | 0.435 | 2.287 | 0.412 |

- **Supervised baseline:** it overfits after about 10 epochs, and its test accuracy stays below 0.40.
- **SimCLR pretraining:** the contrastive loss keeps decreasing over 20 epochs, from 5.2074 to 5.1429.
- **SimCLR fine-tuning:**
  - The model starts with slightly better performance than the baseline and converges faster in the first epochs.
  - It reaches a higher test accuracy (about 0.41 against 0.39) and a lower test loss.
  - Its gap between training and test curves is smaller.

**Limitations:**
- Pretraining ran for 10 and 20 epochs, far below the 100 epochs recommended in the brief.
- The fine-tuning outputs after 10 pretraining epochs are no longer in the notebook, because the cell was re-run. They are kept in the report annex.
- The summary table on page 5 of the report has the 10-epoch and 20-epoch SimCLR rows swapped. The table above follows the training logs.

## Files

- [simclr_cifar100.ipynb](simclr_cifar100.ipynb): baseline, augmentations, SimCLR model and loss, pretraining and fine-tuning, with outputs and loss curves
- [report.pdf](report.pdf): submitted report with figures and full training logs

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
jupyter notebook hw3-simclr/simclr_cifar100.ipynb
```

CIFAR-100 downloads to `hw3-simclr/data/` on first run, and that folder is git-ignored. A GPU is needed. In the recorded runs, one supervised epoch took about 35 seconds.
