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

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = "I love machine learning."

token_ids = tokenizer.encode(text)

print(token_ids)

decoded_text = tokenizer.decode(token_ids)

print(decoded_text)
```

### What happens internally?

1. Load the GPT-2 vocabulary and merge rules.
2. Encode text into byte-level token units.
3. Map token units to integer IDs.
4. Return the sequence of IDs.

The output is:

\[
X=[x_1,x_2,x_3,\ldots,x_T]
\]

Where \(T\) represents sequence length.

---

# 4. Token Embeddings

Token IDs are categorical identifiers.

For example, token ID 40 is not mathematically more similar to token ID 41 than token ID 900.

We need a learnable representation for every token.

This is the purpose of the embedding matrix.

## 4.1 Embedding matrix

\[
W_E\in\mathbb{R}^{V\times D}
\]

Where:

- \(V\): Vocabulary size.
- \(D\): Embedding dimension.
- \(W_E\): Learnable embedding matrix.

For GPT-2 Small:

\[
W_E\in\mathbb{R}^{50257\times768}
\]

Each row represents one vocabulary token.

When a token ID is supplied, the model retrieves the corresponding row.

### Formula

\[
E=W_E[X]
\]

Where:

- \(X\): Token IDs.
- \(W_E\): Embedding matrix.
- \(E\): Token embedding representations.

For a sequence containing five tokens:

\[
E\in\mathbb{R}^{B\times T\times D}
\]

With:

- Batch size \(B=1\).
- Sequence length \(T=5\).
- Embedding dimension \(D=768\).

Therefore:

\[
E\in\mathbb{R}^{1\times5\times768}
\]

## 4.2 PyTorch implementation

```python
import torch
import torch.nn as nn

vocab_size = 50257
embedding_dim = 768

token_embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

token_ids = torch.tensor([
    [40, 1842, 4572, 4673, 13]
])

embeddings = token_embedding(token_ids)

print(embeddings.shape)
```

Output:

```text
torch.Size([1, 5, 768])
```

### Understanding nn.Embedding

`nn.Embedding(V, D)` creates a learnable matrix containing \(V\times D\) parameters.

The token IDs are used as row indices to retrieve the corresponding vectors.

The embedding parameters are updated during training through backpropagation.

---

# 5. Positional Embeddings

Token embeddings represent token identity, but they do not independently encode token position.

Consider:

```text
Dog bites man.
Man bites dog.
```

The same words in a different order produce different meanings.

GPT-2 uses learned absolute positional embeddings.

## 5.1 Positional embedding matrix

\[
P\in\mathbb{R}^{L\times D}
\]

Where:

- \(L\): Maximum context length.
- \(D\): Embedding dimension.

For GPT-2 Small:

\[
P\in\mathbb{R}^{1024\times768}
\]

Every position has a trainable positional vector.

For a sequence of five tokens, the model retrieves:

\[
P_0,P_1,P_2,P_3,P_4
\]

## 5.2 Combining token and positional embeddings

The formula is:

\[
H_0=E+P
\]

Where:

- \(E\): Token embeddings.
- \(P\): Positional embeddings.
- \(H_0\): Initial hidden representations.

The addition combines token identity and positional information.

## 5.3 PyTorch implementation

```python
context_length = 1024

position_embedding = nn.Embedding(
    num_embeddings=context_length,
    embedding_dim=embedding_dim
)

positions = torch.arange(
    token_ids.shape[1]
).unsqueeze(0)

position_vectors = position_embedding(positions)

x = embeddings + position_vectors

print(x.shape)
```

Output:

```text
torch.Size([1, 5, 768])
```

The initial Transformer input has the shape:

\[
H_0\in\mathbb{R}^{B\times T\times D}
\]

**Important:** GPT-2 uses learned absolute positional embeddings, not sinusoidal positional encodings.

---

# 6. Self-Attention

Self-attention is the central mechanism that allows tokens to retrieve contextual information from other tokens.

For example:

```text
The cat sat on the mat because it was tired.
```

Self-attention allows the representation of `it` to incorporate information from relevant preceding tokens, such as `cat`.

It operates using three projections:

- Query (Q)
- Key (K)
- Value (V)

## 6.1 Query, Key and Value

An information retrieval analogy:

| Component | Purpose |
|---|---|
| Query | What information am I looking for? |
| Key | What information does this token represent for matching? |
| Value | What information can this token provide? |

The three projections are calculated from the same input representation.

### Equations

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

Where:

- \(X\): Input hidden representations.
- \(W_Q\): Query projection weights.
- \(W_K\): Key projection weights.
- \(W_V\): Value projection weights.

For one attention head:

\[
W_Q,W_K,W_V
\in\mathbb{R}^{768\times64}
\]

Therefore:

\[
Q,K,V\in\mathbb{R}^{B\times T\times64}
\]

Each projection has its own learnable parameters.

---

# 7. Attention Scores

The model calculates similarity between queries and keys.

### Formula

\[
S=QK^T
\]

Where:

- \(Q\): Query matrix.
- \(K^T\): Transposed key matrix.
- \(S\): Attention score matrix.

For a sequence containing five tokens:

\[
S\in\mathbb{R}^{5\times5}
\]

Each row contains the scores for one query token against all key tokens.

Higher scores indicate stronger compatibility between a query and a key.

## 7.1 Why transpose K?

Matrix multiplication requires compatible dimensions.

For:

\[
Q\in\mathbb{R}^{T\times d_k}
\]

And:

\[
K\in\mathbb{R}^{T\times d_k}
\]

We transpose K:

\[
K^T\in\mathbb{R}^{d_k\times T}
\]

Therefore:

\[
QK^T\in\mathbb{R}^{T\times T}
\]

This produces a pairwise attention score for every query-key combination.

---

# 8. Scaled Dot-Product Attention

As the key dimension increases, dot-product scores can become large in magnitude.

Large scores can make softmax excessively concentrated, resulting in small gradients.

To address this, the attention scores are scaled.

### Formula

\[
S_{scaled}=\frac{QK^T}{\sqrt{d_k}}
\]

Where:

- \(d_k\): Key dimension.
- \(\sqrt{d_k}\): Scaling factor.

For GPT-2 Small:

\[
d_k=64
\]

\[
\sqrt{64}=8
\]

Therefore:

\[
S_{scaled}=\frac{QK^T}{8}
\]

### Why square root?

Assuming the components of queries and keys have approximately unit variance and are independent, the variance of their dot product grows proportionally to \(d_k\).

Dividing by \(\sqrt{d_k}\) approximately stabilizes the score variance.

This helps maintain more suitable softmax values and gradients.

---

# 9. Causal Masking

GPT-2 is autoregressive.

It must predict the next token without accessing future tokens.

For example:

```text
The cat sat down
```

When predicting `sat`, the model cannot use `down`.

Causal masking prevents this information leakage.

## 9.1 Causal mask matrix

For a sequence of four tokens:

\[
M=
\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}
\]

The mask is added to the scaled attention scores:

\[
S'=S_{scaled}+M
\]

Why negative infinity?

Because:

\[
e^{-\infty}=0
\]

After softmax, future positions receive zero attention probability.

The resulting attention matrix is lower triangular.

Each token can attend to itself and preceding tokens, but not future tokens.

---

# 10. Softmax

Attention scores are converted into normalized probabilities.

### Formula

\[
\operatorname{softmax}(z_i)
=
\frac{e^{z_i}}{\sum_j e^{z_j}}
\]

Where:

- \(z_i\): Individual score.
- \(e^{z_i}\): Exponential of the score.
- Denominator: Sum of exponentials of all scores in the same row.

Properties:

1. Every probability is non-negative.
2. Probabilities sum to one.
3. Larger scores generally receive higher probabilities.

### Attention probability matrix

\[
A=\operatorname{softmax}(S')
\]

Where \(A\) represents normalized attention weights.

The softmax is applied independently to each query token's row.

---

# 11. Weighted Value Aggregation

After calculating attention weights, the model retrieves information from value vectors.

### Formula

\[
O=AV
\]

Where:

- \(A\): Attention probability matrix.
- \(V\): Value vectors.
- \(O\): Attention output.

Each output token representation becomes a weighted combination of the accessible value vectors.

The complete scaled dot-product attention equation is:

\[
\boxed{
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
}
\]

This is the central mathematical operation of Transformer attention.

---

# 12. Implementing One Self-Attention Head

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelfAttentionHead(nn.Module):

    def __init__(self, embedding_dim, head_dim, context_length):

        super().__init__()

        self.query = nn.Linear(embedding_dim, head_dim)
        self.key = nn.Linear(embedding_dim, head_dim)
        self.value = nn.Linear(embedding_dim, head_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Query, Key and Value projections
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Attention scores
        scores = q @ k.transpose(-2, -1)

        # Scaling
        scores = scores / math.sqrt(k.shape[-1])

        # Causal masking
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        # Softmax
        attention_weights = F.softmax(scores, dim=-1)

        # Weighted value aggregation
        output = attention_weights @ v

        return output
```

### Code-to-mathematics mapping

| Code | Mathematical operation |
|---|---|
| `self.query(x)` | \(Q=XW_Q\) |
| `self.key(x)` | \(K=XW_K\) |
| `self.value(x)` | \(V=XW_V\) |
| `q @ k.transpose(...)` | \(QK^T\) |
| `scores / math.sqrt(...)` | Scaling |
| `masked_fill(...)` | Causal masking |
| `F.softmax(...)` | Softmax |
| `attention_weights @ v` | \(AV\) |

### Important implementation concepts

**nn.Linear**

Implements a learnable affine transformation:

\[
Y=XW+b
\]

**register_buffer**

Registers a tensor as part of the module's state without making it a trainable parameter.

The causal mask is a buffer because it is not learned.

**Autograd**

PyTorch tracks differentiable operations in the forward pass and calculates gradients during backpropagation.

---

# 13. Multi-Head Attention

One attention head has a limited representation subspace.

Multiple attention heads allow the model to learn different relationships in parallel.

GPT-2 Small uses:

\[
h=12
\]

Each head has:

\[
d_{head}=64
\]

The concatenated representation has:

\[
12\times64=768
\]

dimensions.

## 13.1 Mathematical formulation

For each head:

\[
head_i=
\operatorname{Attention}
(XW_Q^i,XW_K^i,XW_V^i)
\]

The outputs are concatenated:

\[
C=\operatorname{Concat}(head_1,\ldots,head_{12})
\]

Then transformed using an output projection:

\[
\operatorname{MultiHead}(X)=CW_O
\]

Where \(W_O\) is the output projection matrix.

For GPT-2 Small:

\[
W_O\in\mathbb{R}^{768\times768}
\]

The output projection allows information from different heads to be combined.

---

# 14. Multi-Head Attention Implementation

GPT-2 uses a fused QKV projection.

Instead of three separate linear layers, one projection generates all three sets of features.

```python
class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Fused QKV projection
        self.qkv = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        # Output projection
        self.proj = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Q, K and V together
        qkv = self.qkv(x)

        q, k, v = qkv.split(C, dim=-1)

        # Separate attention heads
        q = q.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Causal scaled dot-product attention
        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

        # Merge heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(B, T, C)

        # Output projection
        return self.proj(output)
```

### Tensor shape transformations

Initial input:

\[
X\in\mathbb{R}^{B\times T\times768}
\]

After QKV projection:

\[
QKV\in\mathbb{R}^{B\times T\times2304}
\]

Each of Q, K and V:

\[
\mathbb{R}^{B\times T\times768}
\]

After splitting into 12 heads and transposing:

\[
Q,K,V\in\mathbb{R}^{B\times12\times T\times64}
\]

After attention:

\[
O\in\mathbb{R}^{B\times12\times T\times64}
\]

After merging heads:

\[
O\in\mathbb{R}^{B\times T\times768}
\]

After output projection:

\[
O\in\mathbb{R}^{B\times T\times768}
\]

The embedding dimension is preserved.

**Implementation note:** PyTorch's `scaled_dot_product_attention` handles the scaled attention calculation and causal masking internally. Its available execution backend depends on the hardware and tensor configuration.

---

# 15. GPT-2 Transformer Block: Initial Architecture

A GPT-2 Transformer block contains two main sublayers:

1. Multi-head self-attention.
2. Feed-forward network (MLP).

It also uses:

- Layer normalization.
- Residual connections.

GPT-2 uses a pre-LayerNorm arrangement.

Its equations are:

\[
X'=X+\operatorname{Attention}(\operatorname{LN}(X))
\]

\[
Y=X'+\operatorname{MLP}(\operatorname{LN}(X'))
\]

Where:

- \(X\): Original block input.
- \(\operatorname{LN}\): Layer normalization.
- Attention: Multi-head causal self-attention.
- MLP: Feed-forward neural network.
- \(X'\): Intermediate representation.
- \(Y\): Final block output.

The residual connections preserve a direct information and gradient path around each sublayer.

The detailed implementation of LayerNorm, residual connections and MLP is the next section of this study.

---

# 16. Architecture Summary

Current understanding of the GPT-2 forward path:

```text
Input Text
    |
    v
Byte-Level BPE Tokenizer
    |
    v
Token IDs
    |
    v
Token Embeddings
    |
    +------ Positional Embeddings
    |                 |
    +-------- Add ----+
              |
              v
       Initial Hidden States
              |
              v
     Transformer Block 1
              |
              v
     Transformer Block 2
              |
              v
             ...
              |
              v
     Transformer Block 12
              |
              v
       Language Modelling Head
              |
              v
        Vocabulary Logits
              |
              v
          Softmax
              |
              v
       Next Token Probabilities
```

The language modelling head and the remaining training and inference operations will be studied separately.

---

# 17. Important Mathematical Reference

| Component | Formula |
|---|---|
| Autoregressive objective | \(P(X)=\prod_t P(x_t\mid x_{<t})\) |
| Token embeddings | \(E=W_E[X]\) |
| Positional embeddings | \(H_0=E+P\) |
| Query projection | \(Q=XW_Q\) |
| Key projection | \(K=XW_K\) |
| Value projection | \(V=XW_V\) |
| Attention scores | \(S=QK^T\) |
| Scaling | \(S/\sqrt{d_k}\) |
| Causal masking | \(S'=S/\sqrt{d_k}+M\) |
| Attention weights | \(A=\operatorname{softmax}(S')\) |
| Value aggregation | \(O=AV\) |
| Multi-head attention | \(\operatorname{Concat}(head_i)W_O\) |

---

# 18. Key Takeaways

1. GPT-2 is a decoder-only autoregressive Transformer.
2. It predicts the next token using preceding tokens.
3. Byte-Level BPE converts text into token IDs.
4. Token embeddings convert token IDs into trainable vectors.
5. Learned positional embeddings encode absolute token positions.
6. Self-attention uses Query, Key and Value projections.
7. Scaled dot-product attention calculates contextual relationships.
8. Causal masking prevents access to future tokens.
9. Softmax converts attention scores into normalized weights.
10. Value aggregation retrieves contextual information.
11. Multi-head attention runs multiple attention mechanisms in parallel.
12. PyTorch autograd calculates gradients for differentiable operations.

---

# 19. Primary References

### Research paper

- [Language Models are Unsupervised Multitask Learners — OpenAI (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)

### Original implementation

- [OpenAI GPT-2 Repository](https://github.com/openai/gpt-2)
- [OpenAI GPT-2 Model Implementation](https://github.com/openai/gpt-2/blob/master/src/model.py)

### Educational implementation

- [Andrej Karpathy — llm.c](https://github.com/karpathy/llm.c)

### Libraries

- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [tiktoken](https://github.com/openai/tiktoken)

---

# 20. Study Progress

- [x] Understand autoregressive language modelling.
- [x] Understand GPT-2 configurations.
- [x] Understand Byte-Level BPE.
- [x] Implement token embeddings.
- [x] Implement learned positional embeddings.
- [x] Derive Query, Key and Value projections.
- [x] Understand scaled dot-product attention.
- [x] Understand causal masking.
- [x] Understand softmax and value aggregation.
- [x] Implement one attention head.
- [x] Understand and implement multi-head attention.
- [ ] Understand LayerNorm mathematically and in code.
- [ ] Understand residual connections.
- [ ] Implement the GPT-2 MLP and GELU activation.
- [ ] Assemble the complete Transformer block.
- [ ] Implement all 12 Transformer blocks.
- [ ] Implement the language modelling head.
- [ ] Understand cross-entropy loss and next-token targets.
- [ ] Implement backpropagation and AdamW training.
- [ ] Implement inference and autoregressive generation.
- [ ] Understand KV caching and generation optimization.
- [ ] Build and test GPT-2 Small end-to-end.

**Project goal:** Build an educational GPT-2 Small implementation in PyTorch, understand every major operation, and document the implementation and experiments in a public GitHub repository.

