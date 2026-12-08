# HW1: Decoder-only transformer from scratch

A GPT-style decoder-only transformer, implemented component by component in PyTorch and trained as a language model on TinyStories.

## Problem and objective

Implement the building blocks of a modern decoder-only transformer, check each of them with the notebook's tests, assemble the model, then train it on next-token prediction and study the training and validation losses.

## Approach

- **Components:**
  - token embeddings
  - sinusoidal positional encoding
  - multi-head self-attention with QK-norm: LayerNorm without learnable parameters on queries and keys, and no bias on the Q, K and V projections
  - SwiGLU feed-forward network
  - pre-LayerNorm transformer blocks with residual connections and dropout
- **Data:** the first 12,000 stories of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), tokenized with the GPT-2 tokenizer (`tiktoken`, vocabulary of 50,257). The 90/10 split gives 2,352,219 training tokens and 261,358 validation tokens.
- **Training:**
  - cross-entropy next-token loss, context length 64, batch size 128
  - AdamW with betas (0.9, 0.95) and weight decay 0.1, which is not applied to biases and norm parameters
  - losses estimated on 30 batches every 500 steps
- **Two configurations:**
  - The first, larger model has 76,723,281 trainable parameters.
  - The second is smaller and more regularized: embedding size 256, 4 layers, 8 heads, dropout 0.2, learning rate 2e-4, 4,000 steps. It has 29,990,993 trainable parameters.

## Results

- **First configuration:** training and validation losses both drop quickly at first. After about 40% of training, the validation loss rises while the training loss keeps falling, a clear case of overfitting (figure in the report).
- **Second configuration:** both losses decrease steadily, from 10.9865 (train) and 10.9972 (validation) at step 0 to 2.4563 and 2.6875 at step 3,999. Training is more stable, but the losses stay above the best point of the first run.

**Limitation:** the notebook was re-run with the second configuration, so it only contains that run. The first run's hyperparameters and loss curve are only available in [report.pdf](report.pdf).

## Files

- [decoder_only_transformer.ipynb](decoder_only_transformer.ipynb): implementation, unit tests and training run, with outputs
- [report.pdf](report.pdf): submitted report

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
jupyter notebook hw1-transformer-from-scratch/decoder_only_transformer.ipynb
```

TinyStories downloads on first run. The recorded training run (4,000 steps) took about 28 minutes on a GPU.
