*This project has been created as part of the 42 curriculum by mryahi-e.*

# RAG Against the Machine: Codebase Question Answering

A fast, lightweight, and modular **Retrieval-Augmented Generation (RAG)** pipeline designed to index, retrieve, and answer technical questions about the [vLLM](https://github.com/vllm-project/vllm) repository.

---

## Table of Contents
- [Description](#description)
- [System Architecture](#system-architecture)
- [Chunking Strategy](#chunking-strategy)
- [Retrieval Method](#retrieval-method)
- [Performance Analysis](#performance-analysis)
- [Design Decisions](#design-decisions)
- [Challenges Faced](#challenges-faced)
- [Instructions](#instructions)
- [Example Usage](#example-usage)
- [Resources](#resources)

---

## Description

Large Language Models (LLMs) have static knowledge cutoffs and lack awareness of private, recent, or evolving codebases. Rather than retraining or fine-tuning models at high compute cost, this project implements a **Retrieval-Augmented Generation (RAG)** pipeline.

### Project Goals
- **Index**: Ingest raw Python, Markdown, and text documents into an inverted index.
- **Retrieve**: Use Okapi BM25 to locate the most relevant code and documentation spans with character-level accuracy.
- **Generate**: Ground the compact open-source model `Qwen/Qwen3-0.6B` with retrieved context to produce concise, factual answers without hallucination.
- **Evaluate**: Measure retrieval accuracy using standard Information Retrieval metrics (Recall@K with IoU span matching).

---

## System Architecture

The pipeline follows Object-Oriented Programming (OOP) principles, isolating each stage into dedicated classes with zero shared mutable state.

```
                    Raw Corpus (data/raw/)
                              │
                              ▼
                        [ ChunkAll ]
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
      Markdown / Text Chunker           Python AST Chunker
               └──────────────┬──────────────┘
                              │ Chunks
                              ▼
                         [ Indexer ]
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
       chunks.json                   inverted_index.json
       (data/processed/)             (data/processed/)
                              │
                        User Question
                              │
                              ▼
                     [ BM25Retriever ]
                              │ Top-k Character Spans
                              ▼
                     [ RAGGenerator ]
                              │ Prompt + Qwen3-0.6B
                              ▼
                   Answer / JSON Output
```

### Component Overview
| Component | Source File | Role |
| :--- | :--- | :--- |
| **`ChunkAll`** | [src/chunker.py](src/chunker.py) | Coordinates document chunking based on file extension. |
| **`Indexer`** | [src/indexer.py](src/indexer.py) | Scans the corpus, tokenizes text, and builds the inverted index. |
| **`BM25Retriever`** | [src/retriever.py](src/retriever.py) | Computes BM25 scores and ranks relevant chunks. |
| **`RAGGenerator`** | [src/generator.py](src/generator.py) | Builds prompts and runs causal inference with `Qwen/Qwen3-0.6B`. |
| **`Evaluator`** | [src/evaluator.py](src/evaluator.py) | Calculates Recall@K using Intersection over Union (IoU $\ge 0.05$). |
| **`RAGPipeline`** | [src/cli.py](src/cli.py) | High-level orchestrator connecting indexing, search, and generation. |
| **`RAGCLI`** | [src/__main__.py](src/__main__.py) | Command-line interface built on Python Fire. |
| **`Data Models`** | [src/models.py](src/models.py) | Pydantic schemas validating inputs, outputs, and JSON files. |

---

## Chunking Strategy

Splitting text blindly by character count breaks code blocks and divides headings from content. This project implements a **format-aware chunking strategy**:

1. **Python Source Files (`.py`)**:
   - Parses code using Python's standard `ast` (Abstract Syntax Tree) module.
   - Extracts top-level classes, functions, and statements as self-contained logical units.
   - If a function exceeds `max_chunk_size`, it recursively splits along line breaks.
   - Falls back gracefully to text chunking if the file contains syntax errors.
2. **Markdown Files (`.md`)**:
   - Detects Markdown headings (`# ` to `###### `) outside of fenced code blocks.
   - Splits documents into logical sections while preserving the parent heading context.
3. **Plain Text Files (`.txt`)**:
   - Splits hierarchically: first trying double newlines (`\n\n`), then single newlines (`\n`), and finally spaces (` `).

### Chunk Size Trade-offs
- **Too small (< 200 characters)**: High keyword concentration but lacks the surrounding context needed by the generator.
- **Too large (> 2000 characters)**: Dilutes BM25 term frequency scores, wastes LLM prompt budget, and violates the 42 project constraint (chunks $> 2000$ characters are strictly invalid).
- **Default limit**: Clamped between 50 and 2000 characters (default: **2000 characters**).

---

## Retrieval Method

Candidate chunks are retrieved and ranked using **Okapi BM25** with Robertson-Spärck Jones Inverse Document Frequency (IDF).

### Scoring Formula
$$\text{Score}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

$$\text{IDF}(q) = \ln \left( \frac{N - n(q) + 0.5}{n(q) + 0.5} + 1 \right)$$

- $f(q, D)$: Term frequency of query word $q$ in chunk $D$.
- $|D|$ and $\text{avgdl}$: Token length of chunk $D$ and average chunk length in the corpus.
- $N$ and $n(q)$: Total number of chunks and number of chunks containing word $q$.
- **$k_1 = 1.2$**: Regulates term frequency saturation (diminishing returns for repeating words).
- **$b = 0.55$**: Document length normalization factor (tuned to avoid penalizing longer code chunks).

### Ranking Workflow
1. The query is lowercased, stripped of punctuation, and filtered through stop words.
2. Candidate chunks are quickly gathered from the inverted index postings.
3. Chunks are scored and sorted in descending order.
4. Top-$k$ results are returned as `MinimalSource` objects with exact `file_path`, `first_character_index`, and `last_character_index`.

---

## Performance Analysis

The system was benchmarked on the public vLLM dataset using **Recall@K** with an Intersection over Union threshold ($\text{IoU} \ge 0.05$):

### Retrieval Quality
| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Minimum Requirement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Documentation Questions** | 71.0% | 82.0% | **86.0%** | 89.0% | $\ge 80.0\%$ (Pass) |
| **Code Questions** | 37.4% | 54.5% | **63.6%** | 70.7% | $\ge 50.0\%$ (Pass) |

### System Performance & Throughput
- **Indexing Speed**: Ingests and indexes all **36,700+ chunks** in **~13 seconds** (well within the 300s / 5-minute requirement).
- **Retrieval Throughput**: Evaluates **200 test questions** in **~24 seconds** (~8.3 questions/sec, well within the 90-second limit).
- **Generation**: Executes deterministically with greedy decoding (`do_sample=False`) on CPU within standard memory bounds.

---

## Design Decisions

1. **Object-Oriented Structure**: Every subsystem is encapsulated in its own class, making components modular, testable, and reusable.
2. **AST-Guided Parsing**: Using Python's `ast` ensures code chunks represent complete functions or classes rather than arbitrary line cuts.
3. **BM25 over Simple TF-IDF**: BM25's length normalization and term saturation prevent long files with repeated variable names from overwhelming search results.
4. **Pydantic Validation**: All outputs strictly conform to predefined schemas, ensuring compatibility with automated grading harnesses.
5. **Lightweight Local Inference**: `Qwen/Qwen3-0.6B` runs locally without requiring external API keys or expensive GPUs.

---

## Challenges Faced

| Challenge | Cause | Solution |
| :--- | :--- | :--- |
| **Exact Character Spans** | Evaluator checks character offsets (`first_character_index`, `last_character_index`) against original files. | Computed offsets relative to original file text during chunking and line indexing. |
| **Path Normalization** | Datasets expect exact relative paths (e.g. `data/raw/vllm-0.10.1/...`). | Normalized paths via `pathlib.Path.relative_to` during corpus indexing. |
| **Chunk Size Caps** | Chunks $> 2000$ characters invalidate benchmark runs. | Enforced strict clamping and fallback line-splitting in `ChunkAll`. |
| **Edge Cases & Malformed Inputs** | Empty queries, invalid `k`, or missing files. | Added input validation and user-friendly error messages without unhandled stack traces. |

---

## Instructions

### 1. Prerequisites
- Python $\ge$ 3.10 (tested on Python 3.14)
- [`uv`](https://github.com/astral-sh/uv) (recommended package manager) or standard `pip`

### 2. Installation
Install dependencies:
```bash
make install
# or directly:
uv sync
```

### 3. Code Quality & Linting
Run `flake8` and `mypy` strict type checking:
```bash
make lint
```

---

## Example Usage

### 1. Index the Corpus
Build the inverted index and chunks from `data/raw`:
```bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Search Relevant Sources (Single Query)
Retrieve the top-$k$ source spans for a question:
```bash
uv run python -m src search "How to configure OpenAI server?" --k 5
```

### 3. Generate Answer (Single Query)
Retrieve context and generate an answer:
```bash
uv run python -m src answer "How to configure OpenAI server?" --k 5
```

### 4. Search on a Batch Dataset
Run search over a JSON dataset of questions:
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 5. Generate Answers for a Batch Dataset
Generate answers from saved search results:
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 6. Evaluate Retrieval Accuracy (Recall@K)
Evaluate predicted search results against ground truth:
```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

---

## Resources

### References
- **BM25 Algorithm**: Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Information Retrieval.
- **Hugging Face Transformers**: [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)
- **Pydantic V2**: [https://docs.pydantic.dev/latest/](https://docs.pydantic.dev/latest/)
- **vLLM Codebase**: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)

### AI Usage Disclosure
In accordance with the 42 curriculum guidelines:
- **Tasks Assisted by AI**: AI tools were used for exploring class hierarchy patterns, drafting docstrings, generating test edge cases, and verifying mathematical formulas.
- **Human Implementation & Verification**: All core indexing logic, AST parsing, BM25 ranking algorithms, CLI pipelines, and evaluations were reviewed, tested, and validated by the author (`mryahi-e`).
