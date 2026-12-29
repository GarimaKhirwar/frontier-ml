# GPT-2: Architecture, Mathematics & Implementation

> A detailed technical study of GPT-2 Small (124M parameters), covering tokenization, embeddings, positional encoding, self-attention, causal masking and multi-head attention.

**Learning objective:** Understand GPT-2 from mathematical foundations to PyTorch implementation, including what each formula means, why each operation exists, and how the components connect.

---

# 1. Introduction to GPT-2

GPT-2 is a decoder-only Transformer developed by OpenAI.

Its fundamental objective is **autoregressive next-token prediction**.

Given a sequence of tokens, the model predicts the probability distribution of the next token based on previously observed tokens.

### Autoregressive language modelling

The joint probability of a sequence is:

\[
P(x_1,x_2,\ldots,x_T)
=
\prod_{t=1}^{T}P(x_t\mid x_{<t})
\]

Where:

- \(x_t\): Token at position \(t\).
- \(T\): Total sequence length.
- \(x_{<t}\): All preceding tokens.
- \(P(x_t\mid x_{<t})\): Probability of the current token given previous tokens.
- \(\prod\): Product of probabilities.

The model learns to estimate these conditional probabilities.

### How text generation works

1. Receive an input sequence.
2. Convert text into token IDs.
3. Process token IDs through the Transformer.
4. Calculate next-token probabilities.
5. Select or sample a token.
6. Append the selected token to the sequence.
7. Repeat.

---

# 2. GPT-2 Model Configurations

GPT-2 was released in four sizes.

| Configuration | Parameters | Layers | Embedding dimension | Attention heads |
|---|---:|---:|---:|---:|
| Small | 124M | 12 | 768 | 12 |
| Medium | 355M | 24 | 1,024 | 16 |
| Large | 774M | 36 | 1,280 | 20 |
| XL | 1.5B | 48 | 1,600 | 25 |

We use GPT-2 Small for implementation.

### Configuration

```python
GPT2_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "embedding_dim": 768,
    "num_heads": 12,
    "num_layers": 12,
}
```

### Meaning of each parameter

- `vocab_size`: Number of unique token IDs.
- `context_length`: Maximum number of tokens in one context window.
- `embedding_dim`: Dimensionality of token representations.
- `num_heads`: Number of parallel attention heads.
- `num_layers`: Number of Transformer blocks.

### Attention head dimension

\[
d_{head}=\frac{d_{model}}{h}
\]

Where:

- \(d_{model}\): Model embedding dimension.
- \(h\): Number of attention heads.
- \(d_{head}\): Dimension of each attention head.

For GPT-2 Small:

\[
d_{head}=\frac{768}{12}=64
\]

Each attention head operates on 64-dimensional representations.

---

# 3. Tokenization: Byte-Level BPE

Neural networks operate on numerical representations, not raw text.

GPT-2 uses **Byte-Level Byte Pair Encoding (BPE)** to convert text into tokens.

Example:

```text
Input:
I love machine learning.
```

The tokenizer divides text into subword units and maps each unit to an integer ID.

Conceptually:

```python
tokens = [
    "I",
    " love",
    " machine",
    " learning",
    "."
]
```

The actual tokenization depends on the learned vocabulary and merge rules.

## 3.1 How BPE works

BPE starts with smaller units and repeatedly merges frequently occurring adjacent units.

Illustration:

```text
p + l  -> pl
pl + a -> pla
pla + y -> play
```

Frequent sequences can become individual tokens.

GPT-2 uses byte-level encoding, which allows it to represent arbitrary text without needing a separate unknown-token representation for every unseen word.

### Important distinction

BPE is a tokenizer algorithm, not a neural network layer.

The vocabulary and merge rules are learned during tokenizer training and are fixed when using the pretrained GPT-2 tokenizer.

## 3.2 Implementation

Install:

```bash
pip install tiktoken
```

Code:

