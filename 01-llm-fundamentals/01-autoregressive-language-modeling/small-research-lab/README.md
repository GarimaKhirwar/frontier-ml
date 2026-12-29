# Small LLM Research Lab
### From GPT-2 Foundations to Efficient, Optimized Language Models

![Status](https://img.shields.io/badge/Status-Research%20in%20Progress-orange)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)
![Language](https://img.shields.io/badge/Language-Python-blue)
![Focus](https://img.shields.io/badge/Focus-LLM%20Research-purple)

## 1. Overview

**Small LLM Research Lab** is an experimental research and engineering project focused on understanding, optimizing and improving the capabilities of small language models under constrained computational resources.

The project begins with a ground-up implementation and mathematical study of GPT-2, followed by experiments on pretrained small language models, initially targeting **SmolLM2-360M**.

Rather than simply deploying an existing language model, the objective is to investigate how architectural understanding, data engineering, parameter-efficient fine-tuning, model compression, knowledge distillation and inference optimization can improve the efficiency and task-specific capabilities of small LLMs.

The project combines:

- Deep learning and Transformer architecture research.
- Language model training and fine-tuning.
- Model compression and quantization.
- Synthetic data generation and knowledge distillation.
- Inference optimization and systems engineering.
- Benchmarking, evaluation and reproducible experimentation.

The ultimate objective is to develop an efficient, specialized language model and understand the trade-offs between model capability, memory consumption, computational cost and inference latency.

---

## 2. Central Research Question

> How far can we improve the task-specific capabilities and efficiency of small language models through data optimization, parameter-efficient adaptation, knowledge distillation and inference engineering under limited computational resources?

We are particularly interested in understanding whether combining multiple optimization techniques produces better results than applying them independently.

### Research objectives

1. Understand Transformer architectures and autoregressive language modelling from mathematical foundations.
2. Reproduce the GPT-2 architecture using PyTorch.
3. Establish a reproducible local LLM experimentation environment.
4. Benchmark pretrained small language models.
5. Investigate model compression and quantization techniques.
6. Experiment with parameter-efficient fine-tuning.
7. Investigate knowledge distillation and synthetic data generation.
8. Optimize inference performance under CPU and memory constraints.
9. Develop an automated evaluation and benchmarking framework.
10. Publish reproducible experimental results and technical findings.

---

## 3. Initial Research Model

### Primary candidate: SmolLM2-360M

| Property | Initial target |
|---|---|
| Model | SmolLM2-360M |
| Parameters | Approximately 360M |
| Model family | Decoder-only Transformer |
| Model source | Hugging Face |
| Initial inference environment | Local CPU |
| Inference engine | llama.cpp |
| Research framework | PyTorch |
| Model loading and experimentation | Hugging Face Transformers |

**Model repository:**  
https://huggingface.co/HuggingFaceTB/SmolLM2-360M

SmolLM2-360M will serve as our initial experimental model because its relatively small parameter count makes it a practical starting point for studying small-model inference and optimization.

We will not assume it is the optimal model before benchmarking it.

### Comparison models

Additional models may be introduced as controlled comparison points:

- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- TinyLlama-1.1B: https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T

Comparisons will account for differences in architecture, training data, tokenizer, context length and model capabilities.

---

## 4. Hardware Constraints

The project is designed around constrained hardware rather than assuming access to expensive GPU infrastructure.

### Initial development environment

| Component | Available specification |
|---|---|
| CPU | Intel Core i5-7400 |
| RAM | 8 GB |
| GPU | Integrated graphics |
| Dedicated NVIDIA GPU | None |
| Storage | SSD + HDD |
| Primary environment | Windows / Python |

### Computational strategy

We will use a hybrid research environment:

| Environment | Intended usage |
|---|---|
| Local CPU | Quantized inference, profiling, evaluation and small experiments |
| Local PyTorch | Architecture implementation and educational training |
| Cloud GPU | Fine-tuning and computationally intensive experiments |
| llama.cpp | CPU-optimized inference |
| Hugging Face | Model weights, datasets and model experimentation |

The project prioritizes local reproducibility wherever practical.

Cloud GPU usage will be introduced only when experiments exceed local hardware capabilities.

---

# 5. Research Areas

## A. Transformer Architecture and GPT-2 Reproduction

Before modifying pretrained models, we will understand how decoder-only Transformers work internally.

Topics:

- Byte-Level BPE tokenization.
- Token embeddings.
- Learned positional embeddings.
- Query, Key and Value projections.
- Scaled dot-product attention.
- Causal attention masking.
- Multi-head attention.
- Layer normalization.
- Residual connections.
- Feed-forward networks.
- GELU activation.
- Transformer blocks.
- Language modelling heads.
- Cross-entropy loss.
- Backpropagation.
- AdamW optimization.
- Autoregressive generation.

**Deliverable:** A working educational GPT-2 implementation using PyTorch.

---

## B. Model Compression and Quantization

**Research question:** Can we significantly reduce model memory requirements while preserving task performance?

Techniques to investigate:

- FP32 and FP16.
- INT8 quantization.
- INT4 quantization.
- Post-training quantization.
- GPTQ.
- AWQ.
- GGUF quantization formats.
- Importance-matrix quantization.
- Quantization error analysis.

### Initial experiments

| Experiment | Comparison |
|---|---|
| EXP-001 | Higher-precision baseline |
| EXP-002 | INT8 quantization |
| EXP-003 | INT4 quantization |
| EXP-004 | Different GGUF quantization formats |
| EXP-005 | Importance-matrix quantization |
| EXP-006 | Quantization versus task accuracy |

**Research papers:**

- GPTQ: https://arxiv.org/abs/2210.17323
- AWQ: https://arxiv.org/abs/2306.00978

**Expected deliverable:** A comparative study of model size, RAM consumption, inference speed and quality degradation.

---

## C. Parameter-Efficient Fine-Tuning

**Research question:** Can we improve task-specific performance without updating all pretrained model parameters?

Techniques:

- LoRA.
- QLoRA.
- Adapter-based fine-tuning.
- Different LoRA ranks.
- Attention projection adaptation.
- MLP adaptation.
- Adapter merging.

### LoRA formulation

A conventional weight update:

\[
W'=W+\Delta W
\]

LoRA approximates the weight update using two low-rank matrices:

\[
W'=W+\frac{\alpha}{r}BA
\]

Where:

- \(W\): Original pretrained weights.
- \(A,B\): Trainable low-rank matrices.
- \(r\): LoRA rank.
- \(\alpha\): Scaling parameter.

### Initial experiments

- Compare rank 4, 8 and 16.
- Compare attention-only adaptation against attention + MLP adaptation.
- Compare adapter size and trainable parameter count.
- Evaluate task performance before and after fine-tuning.
- Measure generalization and regression.

**Research papers:**

- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314

**Expected deliverable:** Fine-tuned model adapters and a reproducible comparison of fine-tuning configurations.

---

## D. Knowledge Distillation

**Research question:** Can a smaller student model learn useful capabilities from a stronger teacher model?

We will investigate:

- Teacher-student architectures.
- Supervised response distillation.
- Logit-based distillation.
- Temperature scaling.
- KL divergence.
- Dataset generation using teacher models.
- Student model generalization.

### Distillation loss

\[
L_{KD}=T^2D_{KL}
(P_{teacher}^{T}\parallel P_{student}^{T})
\]

A combined objective:

\[
L=\lambda L_{CE}+(1-\lambda)L_{KD}
\]

### Experiments

- Student training using ordinary supervised examples.
- Student training using synthetic examples.
- Response-level distillation.
- Logit-based distillation where teacher logits are available.
- Comparison of different teacher/student combinations.
- Generalization evaluation.

**Research paper:**

https://arxiv.org/abs/1503.02531

**Expected deliverable:** A student-model training pipeline and evaluation of capability relative to model size.

---

## E. Data Engineering and Synthetic Data

**Research question:** Can better data selection and composition improve small-model performance without increasing model size?

Research topics:

- Data deduplication.
- Dataset filtering.
- Quality scoring.
- Synthetic data generation.
- Difficulty-based sampling.
- Curriculum learning.
- Data mixture optimization.
- Contamination detection.
- Training data diversity.

### Experimental conditions

1. Randomly selected training data.
2. Curated high-quality data.
3. Synthetic training data.
4. Difficulty-based training data.
5. Mixed real and synthetic data.

We will use separate training, validation and held-out test datasets.

**Expected deliverable:** Reproducible dataset preparation pipelines and a comparative study of data quality and task performance.

---

## F. Inference and Systems Optimization

**Research question:** How can we reduce inference latency and memory consumption without unacceptable quality degradation?

Topics:

- Prefill and decode.
- KV caching.
- Attention computational complexity.
- Memory bandwidth.
- CPU threading.
- Memory mapping.
- Batch processing.
- Continuous batching.
- Speculative decoding.
- Inference scheduling.
- Model loading optimization.

### KV cache investigation

We will compare generation with and without cached key/value representations.

Experiments:

- KV cache memory consumption.
- Different context lengths.
- Cache precision.
- Generation throughput.
- Prefill latency.
- Decode latency.

### Systems and inference tools

- llama.cpp: https://github.com/ggml-org/llama.cpp
- PyTorch: https://pytorch.org/
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- OpenVINO: https://docs.openvino.ai/

**Expected deliverable:** A local inference benchmarking and optimization framework.

---

## G. Evaluation and Reliability

A model improvement must be measurable.

We will develop an automated evaluation harness to compare different model versions and configurations.

### Evaluation dimensions

| Metric | Purpose |
|---|---|
| Perplexity | Language modelling quality |
| Task accuracy | Correctness on defined tasks |
| Response format compliance | Instruction-following reliability |
| Hallucination rate | Unsupported claims |
| Time to first token | Initial response latency |
| Tokens per second | Generation throughput |
| Peak RAM | Memory consumption |
| Model size | Storage requirements |
| Regression rate | Performance lost on existing capabilities |

We will maintain fixed evaluation datasets and versioned experiment configurations.

---

# 6. Initial Research Hypothesis

## Capability-per-Memory Optimization

Our proposed primary research direction:

> Can a combination of curated training data, parameter-efficient fine-tuning, knowledge distillation and post-training quantization improve task-specific performance per unit of memory and inference cost in small language models?

### Proposed experimental matrix

| Configuration | Data | Adaptation | Quantization |
|---|---|---|---|
| Baseline | Original | None | Q8 |
| EXP-001 | Curated | None | Q8 |
| EXP-002 | Curated | LoRA | Q8 |
| EXP-003 | Synthetic | LoRA | Q8 |
| EXP-004 | Mixed | LoRA | Q4 |
| EXP-005 | Mixed | Distillation + LoRA | Q4 |

We will also maintain a higher-precision reference wherever practical.

This allows us to distinguish the effects of individual techniques from their combined effects.

### Evaluation objectives

We will investigate:

- Does curated data outperform randomly selected data?
- Does synthetic data improve generalization?
- How does LoRA rank influence performance?
- Does distillation improve student-model capabilities?
- How much performance is lost through quantization?
- Does fine-tuning change quantization sensitivity?
- Which configuration provides the best quality/latency/memory trade-off?

No improvement will be claimed without experimental evidence.

---

# 7. Repository Structure

The repository is organized to separate theoretical research, implementation, experiments, datasets and results.

```text
small-llm-research-lab/
│
├── README.md
├── research_proposal.md
├── notes.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── papers/
│   ├── attention.md
│   ├── gpt2.md
│   ├── lora.md
│   ├── quantization.md
│   ├── distillation.md
│   └── inference_systems.md
│
├── models/
│   ├── model_registry.md
│   └── configurations/
│
├── notebooks/
│   ├── 01_tokenization.ipynb
│   ├── 02_embeddings.ipynb
│   ├── 03_attention.ipynb
│   ├── 04_transformer_blocks.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   │
│   ├── gpt2/
│   │   ├── tokenizer.py
│   │   ├── embeddings.py
│   │   ├── attention.py
│   │   ├── transformer_block.py
│   │   ├── model.py
│   │   ├── loss.py
│   │   └── train.py
│   │
│   ├── optimization/
│   │   ├── quantization.py
│   │   ├── lora.py
│   │   ├── distillation.py
│   │   └── pruning.py
│   │
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── cleaning.py
│   │   ├── filtering.py
│   │   ├── synthetic_data.py
│   │   └── dataset_builder.py
│   │
│   ├── inference/
│   │   ├── generation.py
│   │   ├── benchmark.py
│   │   ├── profiling.py
│   │   └── runtime.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       ├── datasets.py
│       ├── evaluate.py
│       └── regression.py
│
├── experiments/
│   │
│   ├── 001_baseline/
│   │   ├── config.yaml
│   │   ├── README.md
│   │   └── results.json
│   │
│   ├── 002_quantization/
│   ├── 003_lora/
│   ├── 004_distillation/
│   ├── 005_data_optimization/
│   └── 006_inference_optimization/
│
├── datasets/
│   ├── README.md
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── results/
│   ├── benchmarks/
│   ├── charts/
│   ├── comparisons/
│   └── reports/
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_attention.py
│   ├── test_model.py
│   └── test_evaluation.py
│
└── docs/
    ├── architecture.md
    ├── experiments.md
    ├── hardware.md
    └── reproduction.md
```

### Directory responsibilities

| Directory | Responsibility |
|---|---|
| `papers/` | Research paper summaries and mathematical notes |
| `models/` | Model registry and configuration |
| `notebooks/` | Interactive learning and exploration |
| `src/gpt2/` | GPT-2 implementation |
| `src/optimization/` | Compression and adaptation techniques |
| `src/data/` | Dataset preparation and synthetic data |
| `src/inference/` | Generation and performance profiling |
| `src/evaluation/` | Metrics and benchmarking |
| `experiments/` | Individual controlled experiments |
| `datasets/` | Dataset documentation and local data |
| `results/` | Experimental results and visualizations |
| `tests/` | Automated correctness tests |
| `docs/` | Technical documentation |

Large model checkpoints, generated datasets and other large binary artifacts will not be committed directly to Git.

---

# 8. Research Methodology

Every experiment will follow a consistent research workflow.

```text
Research Problem
       |
       v
Literature Review
       |
       v
Mathematical Understanding
       |
       v
Implementation
       |
       v
Baseline Measurement
       |
       v
Research Hypothesis
       |
       v
Controlled Experiment
       |
       v
Evaluation
       |
       v
Ablation Study
       |
       v
Results and Analysis
       |
       v
Technical Documentation
```

### Experiment documentation template

Each experiment must document:

| Field | Description |
|---|---|
| Experiment ID | Unique identifier |
| Research question | Problem being investigated |
| Hypothesis | Expected outcome |
| Base model | Model checkpoint and revision |
| Dataset | Dataset and version |
| Configuration | Hyperparameters and settings |
| Baseline | Original measured performance |
| Result | Actual experimental outcome |
| Hardware | CPU, RAM and GPU |
| Training time | Actual duration, where applicable |
| Inference latency | Measured latency |
| Memory | Peak memory usage |
| Conclusion | Supported, rejected or inconclusive |

Experiments should be reproducible through saved configuration files, seeds, model revisions and environment information.

---

# 9. Research Roadmap

| Phase | Research focus | Deliverable |
|---|---|---|
| 1 | GPT-2 architecture and reproduction | Working PyTorch GPT-2 |
| 2 | Local LLM laboratory | SmolLM2 baseline |
| 3 | Quantization and compression | Quantization report |
| 4 | Parameter-efficient fine-tuning | LoRA adapters |
| 5 | Data engineering and distillation | Improved student model |
| 6 | Inference optimization | Optimized inference pipeline |
| 7 | Evaluation and reliability | Automated benchmark framework |
| 8 | Original research | Reproducible technical paper |

### Estimated effort

Approximately 195–250 working hours, subject to experiment complexity and hardware availability.

---

# 10. Frontier Research Extensions

After completing the initial research programme, we intend to explore more advanced ML systems topics.

### Training systems

- Distributed training.
- Data parallelism.
- Tensor parallelism.
- Pipeline parallelism.
- Gradient accumulation.
- Mixed precision.
- Training checkpointing.

### GPU and kernel engineering

- CUDA fundamentals.
- Triton.
- FlashAttention.
- Kernel fusion.
- Memory coalescing.
- GPU profiling.

### Advanced architectures

- Grouped-query attention.
- Mixture of Experts.
- Sparse attention.
- State-space models.
- Hybrid architectures.
- Long-context modelling.

### Post-training and reasoning

- Supervised fine-tuning.
- Direct Preference Optimization.
- Reward modelling.
- Reinforcement learning.
- Process reward models.
- Test-time compute.

### Production inference

- vLLM.
- PagedAttention.
- Continuous batching.
- Speculative decoding.
- Distributed inference.
- Scheduling and load balancing.

These are future research directions, not claims of completed implementation.

---

# 11. Research Papers and References

### Transformer foundations

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
3. [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165)

### Parameter-efficient adaptation

4. [LoRA](https://arxiv.org/abs/2106.09685)
5. [QLoRA](https://arxiv.org/abs/2305.14314)

### Quantization

6. [GPTQ](https://arxiv.org/abs/2210.17323)
7. [AWQ](https://arxiv.org/abs/2306.00978)

### Knowledge distillation

8. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)

### Inference systems

9. [FlashAttention](https://arxiv.org/abs/2205.14135)
10. [Efficient Memory Management for Large Language Model Serving (PagedAttention)](https://arxiv.org/abs/2309.06180)
11. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)

### Scaling laws

12. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

---

# 12. Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Deep learning | PyTorch |
| Model architectures | Hugging Face Transformers |
| Model adaptation | PEFT |
| Tokenization | tiktoken / Hugging Face Tokenizers |
| Local inference | llama.cpp |
| Quantization | GGUF / GPTQ / AWQ tooling |
| Data processing | NumPy, Pandas, Datasets |
| Experiment tracking | CSV / JSON initially |
| Testing | pytest |
| Visualization | Matplotlib |
| Version control | Git and GitHub |

The exact libraries and versions will be recorded in the project environment files as implementation progresses.

---

# 13. Current Project Status

### Phase 1 — GPT-2 foundations

- [x] Understand autoregressive language modelling.
- [x] Study Byte-Level BPE.
- [x] Understand token and positional embeddings.
- [x] Derive Query, Key and Value projections.
- [x] Understand scaled dot-product attention.
- [x] Understand causal masking.
- [x] Implement a single attention head.
- [x] Implement multi-head attention.
- [ ] Implement LayerNorm.
- [ ] Implement residual connections.
- [ ] Implement MLP and GELU.
- [ ] Assemble the Transformer block.
- [ ] Implement the complete GPT-2 architecture.
- [ ] Implement training and generation.

### Phase 2 — Local LLM laboratory

- [ ] Verify local hardware configuration.
- [ ] Set up the inference environment.
- [ ] Download SmolLM2-360M.
- [ ] Run baseline inference.
- [ ] Measure RAM consumption.
- [ ] Measure generation throughput.
- [ ] Create a fixed evaluation dataset.
- [ ] Save baseline results.

### Phase 3 onwards

See the roadmap and experiment directories for planned research.

---

# 14. Research Principles

This project follows several principles:

**1. Understand before optimizing.**

Every major optimization should be understood mathematically and at implementation level.

**2. Establish baselines.**

No improvement will be claimed without a measured comparison against an appropriate baseline.

**3. Separate performance from capability.**

A faster model is not necessarily a better model. We will measure both.

**4. Avoid benchmark overfitting.**

Evaluation data must remain separate from training data.

**5. Reproducibility matters.**

Experiments should include configurations, model versions, dataset versions and hardware details.

**6. Negative results are valuable.**

Failed experiments and unexpected results will be documented rather than hidden.

**7. Distinguish implementation from original research.**

Reproducing an existing method is an engineering achievement. A novel research contribution requires a distinct, testable hypothesis and supporting evidence.

---

# 15. Final Objective

The long-term objective is to develop a strong understanding of the complete lifecycle of language models:

```text
Architecture
    |
    v
Pretraining
    |
    v
Fine-tuning
    |
    v
Model Compression
    |
    v
Inference Optimization
    |
    v
Evaluation
    |
    v
Production Systems
    |
    v
Original Research
```

This repository will serve as a practical research record demonstrating mathematical understanding, implementation ability, experimental discipline and ML systems engineering.

**The goal is not simply to run an LLM. The goal is to understand how to build, modify, optimize, evaluate and improve one.**

---

*Research status: In progress.*

*Initial model: SmolLM2-360M (proposed candidate).*

*Primary research direction: Capability-per-Memory Optimization of Small Language Models.*
