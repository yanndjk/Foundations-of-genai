# HW4: LoRA fine-tuning for LLMs

LoRA layers written from scratch and added to DistilBERT for sentiment classification on IMDB, compared with full fine-tuning and with training only the classification head.

## Problem and objective

Measure how much of the full fine-tuning performance can be kept while training far fewer parameters. Compare full fine-tuning, head-only fine-tuning and LoRA, and study the effect of the LoRA rank and of the layers it is applied to.

## Approach

- **Data:** IMDB reviews, using the 25,000 training reviews (shuffled, seed 42) and 3,200 reviews from the test set.
- **Model:** `distilbert-base-uncased` with a sequence classification head (2 labels) and dropout set to 0.05.
- **Training:** every run uses 1 epoch, batch size 16, AdamW with learning rate 2e-5 and weight decay 0.01, and cross-entropy loss.
- **LoRA:**
  - `LinearWithLoRA` adds `alpha * x A^T B^T` to a frozen linear layer.
  - A is randomly initialized and B starts at zero, so training starts from the pretrained model's output.
  - Adapters can wrap the query, key, value and output projections and both feed-forward layers.
  - The backbone is frozen, and the classification head stays trainable.
  - Alpha is 16.

## Results

| Method | Trainable parameters | Test loss | Test accuracy |
|---|---|---|---|
| Full fine-tuning | 66,955,010 | 0.1887 | 0.9253 |
| Classification head only | 592,130 | 0.3964 | 0.8319 |
| LoRA r=2, query/value/mlp | 721,154 | 0.23518 | 0.90531 |
| LoRA r=8, query/value/mlp | 1,108,226 | 0.21373 | 0.91313 |
| LoRA r=32, query/value/mlp | 2,656,514 | 0.25433 | 0.89313 |
| LoRA r=8, query/value | 739,586 | 0.21482 | 0.91375 |
| LoRA r=8, query/value/key/proj/mlp | 1,255,682 | 0.23936 | 0.90156 |

LoRA parameter counts include the 592,130 parameters of the classification head.

- **Full fine-tuning vs head only:** full fine-tuning is the most accurate. Training only the head is far cheaper but loses about 9 points of accuracy.
- **LoRA:** with 0.7M to 1.3M trainable parameters, LoRA keeps most of the full fine-tuning performance (test accuracy above 0.90).
- **Rank:** going from 2 to 8 helps, while 32 is worse.
- **Layers:** at rank 8, adapting only query and value gives the best result, and adding more layers slightly lowers accuracy. A moderate rank and a focused choice of layers give the best trade-off.

**Limitation:** each configuration was trained once, for one epoch. The rank 8 query/value/mlp setting was run three times in the notebook, with test accuracies of 0.9053, 0.91313 and 0.91156. That spread is the same size as several of the gaps between LoRA configurations.

## Files

- [lora_distilbert_imdb.ipynb](lora_distilbert_imdb.ipynb): data preparation, fine-tuning routine, LoRA layer and experiments, with outputs
- [report.pdf](report.pdf): submitted report

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
jupyter notebook hw4-lora-finetuning/lora_distilbert_imdb.ipynb
```

IMDB and DistilBERT download from Hugging Face on first run. A GPU is needed: the notebook runs nine one-epoch fine-tuning runs on 25,000 reviews.
