# HW2: Decoding strategies for LLMs

Greedy and probabilistic decoding implemented by hand on top of a pretrained LLM, and a comparison of how temperature, top-k and top-p affect the generated text.

## Problem and objective

Generate text token by token with `model.forward()` and the key-value cache, instead of `.generate()`. Implement greedy decoding and probabilistic decoding with temperature, top-k and top-p (nucleus) sampling, then compare fluency, coherence and diversity across settings.

## Approach

- **Model:** [TinyLlama-1.1B-Chat-v0.6](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v0.6) with its tokenizer, in evaluation mode.
- **Decoding:**
  - The first pass runs on the full prompt. Each later step feeds only the last token, together with the cached keys and values.
  - **Greedy decoding** takes the most probable token at each step.
  - **Probabilistic decoding** divides the logits by the temperature, then samples either from the renormalized top-k tokens or from the smallest set of tokens whose cumulative probability reaches top-p.
- **Experiments:**
  - Every setting uses the prompt "Paris is the capital of", 20 new tokens and 4 trials, and records the probability of each selected token.
  - Greedy decoding.
  - Temperature 0.1, 0.7, 1.0 and 1.5 without top-k or top-p.
  - Top-k 1, 5, 10, 50 and 100 at temperature 0.7.
  - Top-p 0.95, 0.9 and 0.85 at temperature 0.7.

## Results

- **Greedy decoding:** gives the same fluent sentence in all four trials, so it has no diversity.
- **Temperature:**
  - Between 0.1 and 0.7, the output stays grammatical with some variation between trials.
  - At 1.5, the distribution flattens and the text stops making sense right after the prompt.
- **Top-k:**
  - Top-k = 1 matches greedy decoding.
  - Raising k from 5 to 100 gradually adds variety in style and formatting. Some abrupt style changes appear at k = 50 and 100, but coherence suffers much less than at high temperature.
- **Top-p:**
  - Top-p behaves like top-k, with a more gradual change.
  - Lowering p from 0.95 to 0.85 restricts sampling and gives more stable, structured outputs.

Full outputs and observations: [report.pdf](report.pdf).

## Files

- [decoding_strategies.ipynb](decoding_strategies.ipynb): decoding functions and all experiments, with outputs
- [report.pdf](report.pdf): submitted report

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
jupyter notebook hw2-llm-decoding-strategies/decoding_strategies.ipynb
```

The model (about 1.1B parameters) downloads from Hugging Face on first run. A GPU is recommended. Sampled outputs change from run to run.
