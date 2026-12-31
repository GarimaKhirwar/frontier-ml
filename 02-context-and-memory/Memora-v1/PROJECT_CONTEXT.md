# MEMORA — Project Context and Development Handoff

**Document purpose:** Transfer project context and development responsibilities to Codex in VS Code.

- **Project name:** MEMORA
- **Parent GitHub repository:** Frontier-ML
- **Target repository subdirectory:** `02-context-and-memory/Memora-v1/`
- **Local project folder:** `D:\VS Code Projects\Frontier-ML\02-context-and-memory\Memora-v1`
- **Development environments:** VS Code + Google Colab
- **Persistent experiment storage:** Google Drive
- **Primary language:** Python
- **Python target:** 3.11+

---

# 1. What We Are Building

MEMORA is an independent AI memory-management system.

The objective is to build a system capable of managing conversational memories intelligently rather than simply storing every conversation as text.

It should understand information, decide what deserves to be remembered, identify relationships between existing and new information, retrieve relevant memories, update outdated information, and consolidate memories over time.

The system should eventually be capable of integrating with AI agents and other LLM-based applications.

This is an applied AI/ML and ML systems engineering project.

We want to understand and implement the underlying concepts, not simply connect existing APIs and call the result an AI memory system.

## Core capabilities

1. Persistent conversational memory.
2. Structured memory extraction.
3. Memory operation classification.
4. Memory updating and version management.
5. Semantic and keyword-based retrieval.
6. Relevance ranking.
7. Memory consolidation and background processing.
8. Model training and evaluation.
9. Agent integration through an API or MCP interface.

# 2. Memory Management Operations

The central part of MEMORA is deciding what action should happen when new information arrives.

We have identified five primary operations and one additional no-operation outcome.

| Operation | Meaning |
|---|---|
| NEW | Create a new memory. |
| UPDATE | Correct or replace an existing memory. |
| EXTEND | Add information to an existing memory without replacing its core content. |
| DERIVE | Infer a new memory from existing memories and new information. |
| FORGET | Remove or invalidate an existing memory. |
| NO-OP | Do nothing because the information does not justify a memory change. |

Examples:

- NEW: A user says they started learning SQL.
- UPDATE: A user's previously stored project status changes.
- EXTEND: A user adds another relevant detail to an existing project.
- DERIVE: Multiple conversations establish a recurring preference.
- FORGET: A user explicitly requests that a stored preference no longer be retained.
- NO-OP: A temporary or irrelevant statement does not need to be remembered.

The system must distinguish between these operations rather than blindly saving every new statement.

# 3. Intended System Architecture

The following is our conceptual architecture. It is a development direction, not a requirement to create a separate file or module for every component.

## A. Input and extraction

Accept conversational messages and identify potentially useful information.

Extract structured information such as:

- Facts
- Preferences
- Events
- Skills
- Projects
- Goals
- Relationships
- Temporal information

## B. Memory representation

Represent memories with useful metadata, such as:

- Memory ID
- Memory content
- Memory type
- Confidence
- Source and provenance
- Creation timestamp
- Last updated timestamp
- Validity or expiration
- Relationships to other memories
- Version information

Choose a schema based on actual implementation requirements. Avoid adding unnecessary fields.

## C. Memory reasoning

Determine whether incoming information represents a new memory or relates to existing information.

Select the appropriate operation:

NEW, UPDATE, EXTEND, DERIVE, FORGET, or NO-OP.

## D. Storage

Use persistent storage for memory records and their metadata.

SQLite is a suitable initial database because it is lightweight and easy to develop with.

SQLAlchemy can be used if it provides a practical benefit.

## E. Retrieval

Retrieve relevant memories using a combination of:

- Semantic similarity
- Keyword matching
- Metadata filtering
- Recency
- Relevance ranking

Avoid relying exclusively on vector similarity.

## F. Consolidation / Dreaming

Introduce background processing that can:

- Identify duplicate memories.
- Merge related information.
- Identify outdated or conflicting memories.
- Derive useful higher-level information.
- Improve memory organization.

This component should be introduced after the core memory pipeline works.

## G. Evaluation

Evaluate each major component independently and evaluate the complete pipeline.

Use measurable metrics and reproducible experiments.

# 4. ML Research and Model Development

We want to train small models for memory-management tasks.

The goal is to learn and evaluate models rather than immediately depend on a large external LLM.

### Initial model development

**Model 1: Memory operation classifier**

Input: New conversational information and relevant existing memory context.

Output: One of the six memory operations.

Start with a simple baseline using traditional ML before moving to a neural model.

**Model 2: Memory relevance ranker**

Input: A query and candidate memories.

Output: Relevance scores or a ranking.

Compare lexical, semantic, and hybrid approaches.

**Model 3: Optional generative memory reasoning model**

Explore a small generative model or parameter-efficient fine-tuning if compute and data availability justify it.

Do not prioritize this before the classifier, retrieval system, and evaluation framework are established.

### Research principles

- Establish simple baselines.
- Build and validate datasets.
- Prevent data leakage.
- Use proper train, validation, and test splits.
- Track experiments.
- Compare models using measurable results.
- Save model checkpoints.
- Record configurations and random seeds.
- Document limitations.
- Do not claim improvements without evaluation evidence.

Potential research datasets to investigate include:

- LongMemEval: https://github.com/xiaowu0162/LongMemEval
- LoCoMo: https://github.com/snap-research/locomo

Evaluate licensing, dataset format, suitability, and preprocessing requirements before adopting them.

# 5. Technology Direction

The intended technology stack is:

| Area | Candidate technology |
|---|---|
| Language | Python |
| Data handling | NumPy, Pandas |
| Validation | Pydantic |
| Database | SQLite |
| Database interface | SQLAlchemy, if needed |
| Traditional ML | Scikit-learn |
| Deep learning | PyTorch |
| Embeddings | Sentence Transformers |
| Model ecosystem | Hugging Face Transformers |
| Fine-tuning | PEFT |
| Dataset handling | Hugging Face Datasets |
| Vector retrieval | FAISS CPU, if needed |
| API | FastAPI |
| Testing | Pytest |
| Version control | Git and GitHub |

Do not install the entire stack at once.

Install dependencies when a particular implementation stage requires them.

Check compatibility before pinning versions.

# 6. Development Environment and Hardware

My local development computer has limited available RAM and an Intel CPU.

Therefore:

- Use the local computer primarily for coding, Git, documentation, lightweight tests, and development.
- Use Google Colab Free for compute-intensive experiments when GPU resources are available.
- Do not assume that Colab will always provide a GPU.
- Keep the system functional on CPU for basic development and testing.
- Do not attempt large-scale model training locally.
- Use small models and datasets initially.

# 7. Three-Part Development Workflow

We are separating responsibilities between three environments.

## A. VS Code — Primary development environment

VS Code is where the main source code will be maintained.

Responsibilities:

- Python implementation
- Project organization
- Configuration
- Tests
- Documentation
- Git operations
- Code review
- Integration of Colab experiment results

GitHub should be the version-controlled source of truth for code.

## B. Google Colab — Experimentation environment

Colab is where we run compute-intensive experiments.

Responsibilities:

- Environment inspection
- GPU inspection
- Dataset preprocessing when compute-intensive
- Training
- Model evaluation
- Benchmarking
- Experiment execution
- Checkpoint generation

Colab sessions are temporary.

Save important outputs to Google Drive before the session ends.

## C. Google Drive — Persistent experiment storage

Google Drive stores:

- Experiment checkpoints
- Important datasets
- Model weights
- Experiment outputs
- Artifacts that need to survive Colab sessions

Do not treat Google Drive as a replacement for Git.

Large generated files should not be committed to Git unless there is a specific reason.

# 8. Colab Upload and Download Convention

We will manually transfer files between VS Code and Colab.

Maintain a clear direction of transfer.

### VS Code → Colab: Upload

Upload only what the experiment requires:

- Python source files
- Notebooks
- Configuration files
- Small necessary input datasets

Do not upload:

- `.git/`
- `.venv/`
- `__pycache__/`
- Unnecessary documentation
- Temporary files
- Unneeded local artifacts

### Colab → VS Code: Download

Download useful outputs:

- Final experiment notebooks
- Updated source code when developed in Colab
- Evaluation results
- Metrics
- Model configuration
- Relevant logs
- Checkpoints only when needed locally

Do not download huge intermediate files without a reason.

### Synchronization safety

Before transferring files:

1. Identify which environment has the latest version.
2. Check whether the destination already contains the file.
3. Avoid overwriting newer changes.
4. Keep filenames consistent.
5. Do not maintain two independently edited copies of the same source file.
6. Verify downloaded files before integrating them into the project.
7. Review Git changes after synchronization.

Never assume that a Colab copy is automatically synchronized with VS Code.

# 9. GitHub Repository Structure and Sparse Checkout

The parent GitHub repository is Frontier-ML.

We only want to work with its `02-context-and-memory/Memora-v1/` subdirectory.

Use Git sparse checkout to retrieve only the required directory.

Example:

```powershell
git clone --filter=blob:none --sparse YOUR_REPOSITORY_URL frontier-ml-local

cd frontier-ml-local

git sparse-checkout set 02-context-and-memory/Memora-v1
```

Do not guess the repository URL.

Important:

Sparse checkout limits the working tree, but Git still tracks the parent repository. Changes inside `02-context-and-memory/Memora-v1/` belong to the Frontier-ML repository.

Do not create another nested Git repository unless explicitly requested.

# 10. Code Quality and Project Organization

These rules are mandatory.

MEMORA must remain simple, clean, minimal, and maintainable.

- Create only files that are necessary.
- Avoid unnecessary folders and modules.
- Avoid excessive abstraction.
- Do not create multiple files for functionality that can reasonably live together.
- Do not duplicate code.
- Avoid redundant configuration files.
- Do not create unnecessary documentation files.
- Do not create placeholder files simply to fill a directory.
- Do not generate extra notebooks without a real experimental purpose.
- Keep temporary scripts and outputs outside the source structure.
- Prefer extending an existing appropriate file over creating another one.
- Keep naming consistent.
- Remove obsolete files only after confirming they are unnecessary.

Before introducing a new file, explain why it is needed.

Do not optimize for repository size or number of files.

Optimize for:

1. Correctness.
2. Simplicity.
3. Readability.
4. Maintainability.
5. Reproducibility.
6. Testability.

# 11. Development Roadmap

Follow an incremental implementation process.

### Stage 1 — Environment and repository setup

- Inspect existing project files.
- Verify Python environment.
- Verify Git.
- Verify package naming.
- Verify Colab and Drive workflow.

### Stage 2 — Memory data model

- Define the initial memory representation.
- Establish validation.
- Implement persistent storage.
- Add database tests.

### Stage 3 — Memory extraction

- Extract structured information.
- Validate extracted information.
- Handle timestamps and provenance.

### Stage 4 — Memory operation classification

- Implement the six operation labels.
- Establish a baseline classifier.
- Prepare training data.
- Evaluate classification performance.

### Stage 5 — Retrieval and ranking

- Implement keyword retrieval.
- Implement semantic retrieval.
- Compare hybrid retrieval.
- Develop a relevance ranker.

### Stage 6 — Memory consolidation

- Identify duplicates.
- Handle conflicts.
- Implement memory extension and consolidation.
- Introduce background processing.

### Stage 7 — Model training and evaluation

- Train small models.
- Track experiments.
- Compare against baselines.
- Save checkpoints.
- Document performance.

### Stage 8 — Agent integration

- Develop an API.
- Introduce agent-facing interfaces.
- Explore MCP integration.

### Stage 9 — End-to-end validation

- Test the complete memory lifecycle.
- Evaluate retrieval quality.
- Evaluate operation decisions.
- Test persistence and recovery.
- Document limitations and results.

Do not jump ahead without validating earlier stages.

# 12. Implementation Rules for Codex

When working on this project:

1. Inspect before editing.
2. Understand existing code before replacing it.
3. Work incrementally.
4. Explain important technical decisions.
5. Do not generate the entire project in one response.
6. Write tests for implemented functionality.
7. Run tests and report actual results.
8. Do not invent execution results.
9. Do not add unnecessary dependencies.
10. Do not change unrelated files.
11. Preserve Git history.
12. Review the final directory structure after each meaningful stage.

After each meaningful implementation stage, remind me to make a Git commit.

Use:

```powershell
git status
git add <relevant-files>
git commit -m "descriptive commit message"
```

Never claim a commit was made unless I confirm it or you have verified the successful command result.

# 13. Immediate Next Steps

The first task is not to implement the AI memory engine.

First:

1. Inspect the Frontier-ML repository.
2. Set up or verify sparse checkout for `02-context-and-memory/Memora-v1/`.
3. Inspect the existing contents of that directory.
4. Identify which files already exist.
5. Identify which files need to be transferred from Colab.
6. Verify the local Git state.
7. Establish a safe upload/download convention.
8. Report the actual project structure.

Do not delete or replace existing files.

Do not create additional files or directories until their necessity is established.

Wait for my confirmation before substantial implementation.

---

**Final engineering principle:**

Build MEMORA as a real, working, measurable AI memory-management system. Keep the implementation understandable and the repository minimal. Prefer a small, correct, well-tested system over a large collection of unnecessary files and abstractions.
