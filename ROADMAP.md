# Learning roadmap

This roadmap starts with GPT-2, then progresses through architecture, training, inference, applied AI engineering, and frontier research. Check prerequisites diagnostically instead of repeating material already mastered. The order is a guide, not a rigid calendar.

## 01 — LLM fundamentals: reconstruct GPT-2

1. Autoregressive language modeling: probability factorization, next-token targets, logits, likelihood, cross-entropy.
2. Tokenization: byte-level BPE, vocabulary, special tokens, tokenization trade-offs.
3. Embeddings: token embeddings, learned positional embeddings, weight tying.
4. Scaled dot-product attention: Q, K, V, scaling, softmax and tensor shapes.
5. Causal self-attention: masks, multi-head attention, batched implementation.
6. Transformer blocks: residuals, LayerNorm, MLP, GELU, pre/post-normalization.
7. GPT-2 architecture: decoder-only stack, configurations, parameter counting, forward pass.
8. Training: batching, backpropagation, AdamW, initialization, learning-rate schedules, regularization.
9. Generation: temperature, top-k, top-p, greedy decoding, sampling.
10. Reconstruction: assemble, train a small model, load compatible weights and verify outputs.

**Milestone:** implement and test a small GPT-2-style model end-to-end.

## 02 — Modern model architectures

1. Positional representations: sinusoidal, learned, RoPE, ALiBi; long-context extensions.
2. RMSNorm and normalization placement; GELU, SiLU, SwiGLU, GeGLU.
3. MHA → MQA → GQA; multi-head latent attention (MLA).
4. Local, sliding-window, block-sparse and linear attention.
5. Dense and sparse mixture-of-experts transformers: router, top-k dispatch, expert utilization, load balancing, expert parallelism.
6. State-space models and selective state spaces (Mamba); hybrid architectures.
7. Compare architectures by parameters, active compute, memory, throughput and quality.

**Milestone:** implement and compare alternative attention and routing mechanisms. MoE is an architectural component, not inherently a replacement for transformers.

## 03 — Inference engineering

1. Prefill versus decode; TTFT, TPOT, throughput, latency, latency percentiles.
2. KV cache: caching, memory estimates, reuse, prefix caching, eviction.
3. FlashAttention: naive baseline, IO complexity, tiling, online softmax, GPU memory hierarchy.
4. PagedAttention: block allocation, fragmentation and continuous batching.
5. Speculative decoding: draft/verify, acceptance/rejection, distribution preservation.
6. Quantization: INT8, INT4, FP8, GPTQ, AWQ, GGUF and quality trade-offs.
7. Static, dynamic and continuous batching; scheduling.
8. GPU and systems basics: CUDA, Triton, kernel fusion, profiling and roofline model.
9. Distributed serving: tensor, pipeline and expert parallelism.
10. vLLM and SGLang; serving benchmarks and resource measurements.

**Milestone:** implement reference optimizations and benchmark against an unoptimized baseline on the available hardware.

## 04 — Training, alignment, reasoning and evaluation

1. Pretraining, dataset quality, deduplication, scaling laws and data mixtures.
2. Distributed training: DDP, FSDP, ZeRO, mixed precision, gradient accumulation and checkpointing.
3. Fine-tuning: SFT, PEFT, LoRA, QLoRA.
4. Preference learning: reward models, RLHF, DPO.
5. Reinforcement learning: PPO, GRPO, verifiable rewards and credit assignment.
6. Reasoning, inference-time scaling, search and verification.
7. Distillation, synthetic data, self-improvement and evaluation.
8. Benchmarks, contamination, ablations, reproducibility, calibration and uncertainty.
9. Multimodal foundation models: vision and audio inputs, modality fusion.

**Milestone:** run small-scale post-training and evaluation experiments with clear baselines and limitations.

## 05 — Backend development

- Pydantic: schemas, validation, serialization, settings.
- FastAPI: typed endpoints, async execution, dependencies, errors, testing, streaming and observability.

## 06 — Generative and agentic AI

- LLM foundations as covered in phases 01–04.
- LangChain: model abstractions, tools, prompt and retrieval composition.
- LangGraph: state, transitions, checkpointing and durable workflows.
- Model Context Protocol (MCP): clients, servers, tools, resources and prompts.
- Retrieval-augmented generation: embeddings, indexes, chunking, retrieval, grounded responses.
- Deep agents: decomposition, tool use, planning, context management, execution and verification.
- Production AI introduction: reliability, deployment, telemetry, cost and failure modes.

## 07 — Production-grade AI

- Security and guardrails: threat models, untrusted inputs, prompt injection defenses, access boundaries.
- LLM evaluation: datasets, metrics, regression suites, calibrated judges and human review.
- Advanced RAG: hybrid search, reranking, query rewriting, citations and retrieval evaluation.
- Agentic memory: state, episodic/semantic memory, memory retrieval, retention and evaluation.
- AgentOps: traces, metrics, debugging, incident handling, cost and latency controls.

## 08 — Loop and harness engineering

- Loop engineering: execution and feedback loops, termination and verification.
- Multi-agent architecture: specialization, coordination, shared state and evaluation.
- Harness engineering: tool contracts, sandboxing, context, retries, observability, recovery, human approval.
- Automated testing: deterministic tests, model behavior tests, adversarial tests and evaluations.
- Practical projects: build reliable tool-using workflows with measurable success criteria.

## 09 — LLM gateways

- Gateway fundamentals: routing, model selection, API abstraction.
- Optimization and reliability: caching, rate limiting, retries, fallbacks, load management.
- Mesh API implementation: provider adapters, request policies, telemetry.
- Gateway-based AI applications: integration, security, evaluations and deployments.
- Project: voice-enabled RAG assistant.

## 10 — Frontier research (continuously updated)

- Architecture, efficient attention and new sequence models.
- Reasoning and test-time compute.
- Agent learning, memory, context engineering and continual learning.
- Scaling, synthetic data, model compression and efficient training.
- Multimodal foundation models and world models.
- Mechanistic interpretability, alignment, evaluation and reliability.

Research topics are checked against primary sources at the time of study, rather than treating this roadmap as a claim about the latest state of the field. Each paper entry separates reported results from verified reproduction and hypotheses.

## 11 — Capstone projects

- End-to-end GPT-2-style model reconstruction.
- Inference optimization benchmark suite.
- Production-grade evaluated RAG service.
- Reliable tool-using agent harness and gateway.
- Voice-enabled RAG assistant.

## Cross-cutting ML foundations

Refresh as diagnostics warrant: linear algebra, probability, optimization, classical supervised and unsupervised learning, statistics, neural networks, experimental design, PyTorch, Python packaging and testing.

Track the current checkpoint in [PROGRESS.md](PROGRESS.md).
