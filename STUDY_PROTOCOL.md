# Study protocol

Every individual topic follows a diagnostic-first learning loop.

1. Ask open-ended questions before explanations. Assess conceptual, mathematical, implementation and debugging knowledge; ask follow-ups when the answer is ambiguous.
2. Identify gaps and tailor the scope. Do not spend equal time on concepts already mastered.
3. Explain the problem, first-principles reasoning, formulas, tensor shapes, intuitions, trade-offs and failure modes.
4. Implement a minimal reference from scratch, then inspect optimized or production code as appropriate. Cite upstream sources and respect their licenses.
5. Run tests: compare with a reference, verify shapes and numerical behavior, cover edge cases, and report environment and commands. Use CPU-friendly examples where possible; label GPU-only tests and unrun benchmarks explicitly.
6. Review research papers when relevant: question, method, evidence, baselines, results, limitations and reproducibility. Verify sources before asserting current frontier claims.
7. Ask a mastery quiz and give a coding/debugging exercise. Revisit gaps before calling the topic complete.
8. Commit cohesive artifacts and update the progress checkpoint. Never claim code was executed or knowledge was mastered without the relevant evidence.

## Topic directory convention

- README.md — motivation, conceptual explanation, key equations, usage and links.
- diagnostic.md — generic questions, not personal answers.
- mathematics.md — derivations when appropriate.
- implementation.py — readable, runnable reference implementation.
- test_implementation.py — tests.
- benchmark.py — optional measured experiment.
- research-notes.md — research sources and evaluation.
- exercises.md — practice and mastery checks.

Only create files relevant to the actual topic; avoid empty placeholders.

## Progress and privacy

Status values: planned, diagnostic, studying, implementing, mastery check, complete. Update PROGRESS.md after meaningful transitions. Public GitHub documentation includes technical content and anonymous topic status, not personal quiz answers, scores or private details by default.

## Commit convention

Make concise, atomic commits describing actual changes:

- docs(autoregression): explain sequence likelihood and training objectives
- feat(attention): implement causal self-attention from scratch
- test(attention): verify masks and tensor dimensions
- perf(inference): benchmark KV-cached decoding
- docs(research): analyze method, evidence and limitations

Track source attribution, dependency versions, random seeds, hardware and limitations where relevant. Include implementation instructions and actual verification results; do not commit secrets, checkpoints or large datasets.
