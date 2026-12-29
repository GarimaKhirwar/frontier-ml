# Research Proposal

## Title

**Capability-per-Memory Optimization of Small Language Models**

## 1. Abstract

Small language models offer an attractive alternative to large language models in environments with limited computational resources. However, reducing model size and inference costs can affect language understanding, reasoning, instruction following and task-specific performance.

This research investigates how data optimization, parameter-efficient fine-tuning, knowledge distillation and model quantization can improve the capability-to-computational-cost trade-off of small language models.

The initial experiments will use SmolLM2-360M as a candidate base model, subject to model-card, licensing and hardware validation. A reproducible baseline will be established before applying individual and combined optimization techniques.

Model quality will be evaluated alongside memory consumption, model size, inference latency and generation speed. Controlled experiments and ablation studies will be used to identify which techniques contribute to improvements and where performance regressions occur.

The objective is to develop a reproducible experimental framework and determine which optimization strategies provide the most useful task-specific capability under constrained computational resources.

## 2. Problem Statement

Large language models can demonstrate strong general-purpose capabilities but often require substantial memory and computational resources.

Small language models reduce these requirements, but they can struggle with complex instructions, domain-specific knowledge, reasoning and reliable output generation.

Several optimization techniques exist, including quantization, parameter-efficient fine-tuning, knowledge distillation and data curation. However, their individual benefits do not necessarily translate into equivalent improvements when combined.

The central problem is to identify how these techniques interact and determine which combinations provide the best balance between model capability, memory consumption and inference efficiency.

## 3. Research Background

This project will investigate five major areas:

1. **Quantization:** Reducing numerical precision to decrease model memory requirements and potentially improve inference efficiency.
2. **Parameter-efficient fine-tuning:** Using LoRA and related techniques to adapt models without updating all model parameters.
3. **Data optimization:** Improving training-data quality through cleaning, deduplication, filtering, difficulty sampling and synthetic-data generation.
4. **Knowledge distillation:** Transferring useful behavior from a larger teacher model to a smaller student model.
5. **Inference optimization:** Improving generation performance through KV caching, runtime configuration, memory management and other inference techniques.

Relevant literature will be reviewed before implementing each experiment.

## 4. Research Gap

Individual optimization methods have been studied extensively. However, their combined effects can vary depending on the model architecture, training data, evaluation tasks and inference environment.

This research will investigate the interaction between these techniques under a constrained-compute setting, with particular attention to task-specific performance and computational efficiency.

## 5. Research Question

**Main research question:**

How can task-specific capability per unit of memory and inference cost be maximized in small language models?

**Sub-questions:**

- How does quantization affect task performance and inference efficiency?
- How much can LoRA improve task-specific performance?
- Does curated training data outperform larger but less carefully selected datasets?
- Can knowledge distillation improve the capabilities of a compact model?
- Which combinations of optimization methods provide the best quality-to-cost trade-off?

## 6. Hypothesis

A carefully selected combination of data curation, parameter-efficient fine-tuning, knowledge distillation and quantization can improve task-specific capability per unit of memory compared with an unoptimized baseline.

The hypothesis will be evaluated through controlled experiments. It will not be assumed to be true in advance.

## 7. Research Objectives

1. Build a reproducible baseline for a small language model.
2. Measure baseline task performance and inference costs.
3. Implement and evaluate quantization techniques.
4. Investigate LoRA-based task adaptation.
5. Evaluate data curation and synthetic-data strategies.
6. Investigate knowledge distillation.
7. Measure inference optimization techniques.
8. Conduct ablation studies and combined experiments.
9. Analyze quality, memory and latency trade-offs.
10. Publish reproducible code, experiment configurations and findings.

## 8. Model Selection

The initial candidate is:

- SmolLM2-360M

Alternative models for comparison:

- Qwen3-0.6B
- TinyLlama-1.1B

Final selection will consider architecture, license, model availability, parameter count, hardware compatibility and evaluation suitability.

## 9. Experimental Methodology

The research will follow a controlled experimental process:

1. Select and validate the base model.
2. Establish an unmodified baseline.
3. Create and freeze a task-specific evaluation dataset.
4. Apply individual optimization techniques.
5. Record performance and resource measurements.
6. Run ablation experiments.
7. Evaluate combinations of optimization techniques.
8. Compare results against the baseline.
9. Analyze failure cases and regressions.
10. Document findings and reproducibility details.

Training, validation and test data will be separated to reduce evaluation leakage.

## 10. Experimental Design

| Experiment | Configuration |
|---|---|
| E0 | Original baseline |
| E1 | Baseline + INT8 quantization |
| E2 | Baseline + INT4 quantization |
| E3 | Curated data + LoRA |
| E4 | Synthetic data + LoRA |
| E5 | Curated data + LoRA + INT4 |
| E6 | Knowledge distillation + LoRA |
| E7 | Combined optimization |

Each experiment will use a recorded configuration. Comparisons will control for model version, tokenizer, evaluation data and inference settings wherever possible.

## 11. Evaluation Metrics

### Model capability

- Task accuracy
- Perplexity
- Instruction-following compliance
- Structured-output validity
- Unsupported-claim rate
- Regression rate on existing capabilities

### Computational efficiency

- Model disk size
- Peak RAM consumption
- Time to first token
- Tokens generated per second
- Prompt processing speed
- Inference latency

The final analysis will consider both model quality and resource consumption rather than treating either as a standalone measure of success.

## 12. Hardware and Compute Constraints

The project will prioritize experiments that can be performed locally.

CPU-based experiments will include model inference, evaluation, profiling, data preparation and suitable small-scale training experiments.

Experiments requiring substantial GPU memory or compute may use available cloud GPU resources.

Hardware specifications, software versions, execution time and compute requirements will be recorded for reproducibility.

## 13. Expected Contributions

The intended research outputs are:

- A reproducible small-LLM experimentation framework.
- A fixed evaluation suite for selected technical tasks.
- A comparison of quantization, LoRA, data optimization and distillation.
- An analysis of capability-versus-memory trade-offs.
- A documented optimized model configuration.
- Reproducible code, experiment logs and technical findings.

These are intended contributions; their success will depend on experimental results.

## 14. Limitations and Risks

- Limited local computational resources.
- Potential dependence on cloud GPU availability.
- Small evaluation datasets may not represent general model capability.
- Synthetic training data may introduce errors or contamination.
- Quantization may reduce model quality.
- Fine-tuning may cause catastrophic forgetting or regressions.
- Results from one model may not generalize to other architectures.

## 15. Project Timeline

The project is estimated at approximately **195–250 hours**.

| Phase | Estimated hours |
|---|---:|
| GPT-2 foundations and reproduction | 30–40 |
| Local LLM setup and baseline | 20–25 |
| Quantization and compression | 15–20 |
| LoRA and PEFT | 15–20 |
| Data engineering and distillation | 25–30 |
| Inference optimization | 25–30 |
| Evaluation and reliability | 15–20 |
| Original research and reporting | 50–65 |

## 16. Research Principles

- Preserve an unmodified baseline.
- Change one major variable at a time when testing individual techniques.
- Use ablations to understand which components contribute to results.
- Record failed experiments and negative findings.
- Avoid claiming general improvements from narrow benchmarks.
- Keep experiments reproducible through versioned configurations and datasets.
- Report limitations and uncertainty transparently.

## 17. References

- Attention Is All You Need — https://arxiv.org/abs/1706.03762
- GPT-2 Technical Report — https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- GPT-3 — https://arxiv.org/abs/2005.14165
- LoRA — https://arxiv.org/abs/2106.09685
- QLoRA — https://arxiv.org/abs/2305.14314
- Knowledge Distillation — https://arxiv.org/abs/1503.02531
- GPTQ — https://arxiv.org/abs/2210.17323
- AWQ — https://arxiv.org/abs/2306.00978
- FlashAttention — https://arxiv.org/abs/2205.14135
- PagedAttention — https://arxiv.org/abs/2309.06180
- Speculative Decoding — https://arxiv.org/abs/2211.17192
