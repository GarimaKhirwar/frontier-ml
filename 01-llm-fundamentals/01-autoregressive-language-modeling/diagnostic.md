# Diagnostic — autoregressive language modeling

Answer in your own words and without external assistance. The questions are diagnostic, not a graded exam. Follow-up questions can be adapted to clarify understanding.

1. Why is GPT called autoregressive? What exactly depends on previous tokens?
2. Given a sequence of tokens `x_1, x_2, ..., x_T`, how would GPT factorize its probability? Use a short sentence as an example.
3. What distinguishes logits, token probabilities and log probabilities?
4. If generation is sequential, how can training calculate losses at multiple token positions in parallel without seeing future tokens?
5. For input tokens `[11, 24, 17, 42]`, what input and target sequences would you construct for next-token training, using three predictions?
6. An output tensor has shape `(8, 128, 50257)`. What does each dimension represent?
7. Why does cross-entropy make sense for language modeling? How does it relate to maximum likelihood?
8. What does GPT-2 directly optimize? How does that differ from factual correctness or logical reasoning?

Do not publish personal responses or scores in this public repository by default.
