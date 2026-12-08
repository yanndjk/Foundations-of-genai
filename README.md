# Foundations of Generative AI

Five homeworks from the Foundations of Generative AI course. They cover a decoder-only transformer written from scratch, decoding strategies for an LLM, SimCLR self-supervised pretraining, LoRA fine-tuning, and diffusion and flow matching on 2D data. Each homework is a completed notebook, kept with its outputs, plus a short report.

## Context

Foundations of Generative AI course, MSc Data Sciences & Business Analytics, ESSEC Business School x CentraleSupélec, 2026.

## Contents

| Folder | What it is | Main result |
|---|---|---|
| [hw1-transformer-from-scratch/](hw1-transformer-from-scratch/) | Decoder-only transformer (pre-LayerNorm, QK-norm attention, SwiGLU feed-forward) built in PyTorch and trained on TinyStories | The first configuration (76.7M parameters) overfits. A smaller, regularized one (29,990,993 parameters) trains stably and reaches a validation loss of 2.6875 after 4,000 steps. |
| [hw2-llm-decoding-strategies/](hw2-llm-decoding-strategies/) | Greedy and probabilistic decoding (temperature, top-k, top-p) with a KV cache on TinyLlama-1.1B-Chat | Greedy decoding is deterministic. Temperature 1.5 breaks coherence, while top-k and top-p add diversity with a much smaller loss of fluency. |
| [hw3-simclr/](hw3-simclr/) | SimCLR contrastive pretraining of a ResNet-18 on CIFAR-100, then fine-tuning for classification | Test accuracy of 0.412 to 0.413 after SimCLR pretraining, against 0.394 for the supervised baseline trained from scratch |
| [hw4-lora-finetuning/](hw4-lora-finetuning/) | LoRA layers written from scratch and added to DistilBERT for IMDB sentiment classification | LoRA reaches 0.89313 to 0.91375 test accuracy with 721,154 to 2,656,514 trainable parameters. Full fine-tuning reaches 0.9253 with 66,955,010, and training only the head reaches 0.8319 with 592,130. |
| [hw5-diffusion-flow-matching/](hw5-diffusion-flow-matching/) | DDPM, DDIM, flow matching and classifier-free guidance on an eight-Gaussians dataset | All three samplers recover the eight modes. At guidance scale 7, diffusion stays close to the modes while flow matching produces strong artifacts. |

Each folder has its own README, the notebook and the submitted report (`report.pdf`).

## How to run

### Prerequisites

- Python 3.10 or later (HW5 uses `float | None` type hints)
- A CUDA GPU for HW1 to HW4. They were run in hosted GPU notebooks. HW5 runs on a CPU.

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Open a homework notebook

```bash
jupyter notebook hw4-lora-finetuning/lora_distilbert_imdb.ipynb
```

Jupyter starts each notebook in its own folder, which is where HW3 downloads CIFAR-100 (`./data/`).

### 3. Run all cells

Datasets and pretrained models download automatically on first run, so no data is stored in this repository:

| Homework | Downloads |
|---|---|
| HW1 | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Hugging Face), GPT-2 tokenizer through `tiktoken` |
| HW2 | [TinyLlama-1.1B-Chat-v0.6](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v0.6) (Hugging Face) |
| HW3 | CIFAR-100 (`torchvision`) |
| HW4 | [IMDB](https://huggingface.co/datasets/imdb) and [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased) (Hugging Face) |
| HW5 | None: the eight-Gaussians data is generated in the notebook |

Running a notebook again retrains its models from scratch, and your numbers can differ slightly from the saved outputs.

## Repository layout

```
Foundations-of-genai/
├── README.md
├── requirements.txt
├── hw1-transformer-from-scratch/
│   ├── decoder_only_transformer.ipynb   embeddings, positional encoding, attention, SwiGLU, decoder, training loop
│   └── report.pdf
├── hw2-llm-decoding-strategies/
│   ├── decoding_strategies.ipynb        greedy and probabilistic decoding with temperature, top-k, top-p
│   └── report.pdf
├── hw3-simclr/
│   ├── simclr_cifar100.ipynb            supervised baseline, augmentations, SimCLR model and loss, fine-tuning
│   └── report.pdf
├── hw4-lora-finetuning/
│   ├── lora_distilbert_imdb.ipynb       full fine-tuning, head-only fine-tuning, LoRA layer and rank/layer sweep
│   └── report.pdf
└── hw5-diffusion-flow-matching/
    ├── diffusion_2d.ipynb               DDPM, RePaint, DDIM, flow matching, classifier-free guidance
    └── report.pdf
```

## Acknowledgements

The course was taught by Spyros Gidaris and Mickael Chen. The notebooks are built on the course's starter notebooks. The instructions and the scaffolding (cells marked `TODO`) come from the course. The implementations, experiments and reports are my own.

## Author

- Yann Djouka ([@yanndjk](https://github.com/yanndjk))

## License

No license is provided because the homeworks are built on course material. All rights are reserved by the author.
