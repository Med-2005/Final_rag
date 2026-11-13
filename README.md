*This project has been created as part of the 42 curriculum by mryahi-e.*

# Retrieval-Augmented Generation (RAG) System

## Description

This project implements a complete, end-to-end Retrieval-Augmented Generation (RAG) pipeline designed to index, search, and answer complex technical questions about the [vLLM](https://github.com/vllm-project/vllm) codebase. 

Autoregressive language models have frozen training datasets and limited context windows. Rather than retraining models, this RAG system ingests an external software repository into a high-speed lexical search index, retrieves the most relevant source code and documentation spans using BM25 ranking, and conditions a local language model (`Qwen/Qwen3-0.6B`) to generate accurate, factually grounded answers.

---

## System Architecture

The project is structured according to Object-Oriented Programming (OOP) principles, ensuring strict separation of concerns, encapsulation, and extensibility across pipeline stages:

```
[ Raw Corpus (data/raw/) ]
           │
           ▼
[ Indexer & ChunkAll ]  ───► Chunks & Inverted Index (data/processed/)
           │
     Query │
           ▼
   [ BM25Retriever ]     ───► Top-K Relevant Spans (MinimalSource)
           │
           ▼
    [ RAGGenerator ]     ───► Prompt Context + Qwen3-0.6B LLM
           │
           ▼
    [ Grounded JSON ]    ───► Output Artifacts (StudentSearchResultsAndAnswer)
```

### Core Components
1. **`ChunkAll` ([src/chunker.py](file:///home/mryahi-e/Desktop/rag/src/chunker.py))**: Unified document chunker providing format-specific splitting for plain text, Markdown, and Python source files.
2. **`PythonChunker` ([src/chunking_py_files.py](file:///home/mryahi-e/Desktop/rag/src/chunking_py_files.py))**: AST-guided chunker that segments Python code into logical syntax blocks (classes, functions).
3. **`Indexer` ([src/indexer.py](file:///home/mryahi-e/Desktop/rag/src/indexer.py))**: Traverses the corpus, tokenizes content with stop-word filtering, constructs an inverted index mapping tokens to document frequencies, and serializes artifacts to disk.
4. **`BM25Retriever` ([src/retriever.py](file:///home/mryahi-e/Desktop/rag/src/retriever.py))**: Implements the Okapi BM25 scoring algorithm with Robertson-Spärck Jones IDF and document length normalization.
5. **`RAGGenerator` ([src/generator.py](file:///home/mryahi-e/Desktop/rag/src/generator.py))**: Assembles prompt templates within token boundaries and performs causal inference using `Qwen/Qwen3-0.6B`.
6. **`Evaluator` ([src/evaluator.py](file:///home/mryahi-e/Desktop/rag/src/evaluator.py))**: Measures retrieval quality via Recall@K using Intersection over Union (IoU $\ge 0.05$) character span matching.
7. **`RAGPipeline` & `RAGCLI` ([src/cli.py](file:///home/mryahi-e/Desktop/rag/src/cli.py), [src/__main__.py](file:///home/mryahi-e/Desktop/rag/src/__main__.py))**: Orchestration and Command-Line Interface powered by Python Fire.
8. **Data Models ([src/models.py](file:///home/mryahi-e/Desktop/rag/src/models.py))**: Pydantic data schemas guaranteeing strict validation across all pipeline exchanges.

---

## Chunking Strategy

A codebase consists of distinct file formats with fundamentally different structures. Splitting documents indiscriminately by character count destroys semantic units. The system implements two distinct chunking strategies coordinated under `ChunkAll`:

### 1. Markdown & Plain Text Chunking (`chunk_md_files`, `chunk_txt_files`)
* Identifies Markdown header boundaries (`# ` through `###### `) outside of fenced code blocks (` ``` `).
* Splits text at section boundaries, maintaining context headings.
* Sub-segments long sections at natural paragraph breaks (`\n\n`), newlines (`\n`), or whitespace to guarantee each chunk remains within the maximum limit (default: 2000 characters).

### 2. Python Code Chunking (`chunk_py_files`)
* Parses code into an Abstract Syntax Tree (AST) using Python's standard `ast` module.
* Extracts top-level module blocks (class definitions, top-level functions, assignments) using character line offsets.
* If a single block exceeds the maximum chunk size, it recursively breaks the block into smaller paragraph/token spans while preserving line alignment.
* Gracefully falls back to text chunking if the Python file contains syntax errors.

### Chunk Size Trade-offs
* **Too Small (< 200 chars)**: May match specific identifiers with high term density, but lacks sufficient context for the generator to understand the surrounding code logic.
* **Too Large (> 2000 chars)**: Dilutes BM25 term frequency scores due to document length penalties, exceeds the token budget of compact LLMs, and violates the moulinette evaluation constraint (chunks $> 2000$ characters invalidate the run).
* **Configurability**: Controlled via the `--max_chunk_size` CLI argument (default: 2000, clamped safely between 50 and 2000).

---

## Retrieval Method

The retrieval engine uses the **Okapi BM25** probabilistic scoring model.

### Mathematical Formulation
For a query $Q$ consisting of terms $q_1, \dots, q_n$, the score of chunk $D$ is computed as:

$$\text{Score}(D, Q) = \sum_{i=1}^n \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where:
* $f(q_i, D)$ is the term frequency of $q_i$ in chunk $D$.
* $|D|$ is the length of chunk $D$ in tokens, and $\text{avgdl}$ is the average token length across all chunks in the corpus.
* $k_1 = 1.2$ calibrates term frequency saturation.
* $b = 0.55$ controls document length normalization (tuned from $0.75$ to balance long code files with concise doc chunks).
* $\text{IDF}(q_i)$ is the Robertson-Spärck Jones Inverse Document Frequency:

$$\text{IDF}(q_i) = \ln \left( \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1 \right)$$

where $N$ is total indexed chunks and $n(q_i)$ is the count of chunks containing term $q_i$.

### Ranking & Retrieval Workflow
1. Query string is lowercased, stripped of punctuation, and filtered through stop words.
2. Relevant candidate chunks containing at least one query term are gathered via inverted index postings.
3. Chunks are scored and sorted in descending order of relevance.
4. Top-$k$ results are returned as `MinimalSource` instances containing exact `file_path`, `first_character_index`, and `last_character_index`.

---

## Answer Generation

* **Model**: Uses `Qwen/Qwen3-0.6B` as the mandatory default model via Hugging Face `transformers` and `torch`.
* **Prompt Construction**: Concatenates retrieved source content with user questions inside an explicit instruction prompt:
  ```text
  Answer the question concisely using only the provided context.
  Context: <retrieved chunks>
  Question: <user question>
  ```
* **Token Management**: The prompt is tokenized with truncation capped at 4096 tokens (within Qwen3's 32k window). The model generates up to 150 new tokens with greedy decoding (`do_sample=False`) for deterministic, grounded outputs without hallucinations.

---

## Performance Analysis

* **Indexing Time**: Indexes the entire vLLM corpus (36,724 chunks) in **~13 seconds**, well within the 5-minute (300s) maximum requirement (`INDEX: OK (13s <= 300s)`).
* **Warm Retrieval Throughput**: Searches 200 questions across code and documentation datasets in **24 seconds** (~8.3 questions/s), well within the 90-second threshold (`THROUGHPUT: OK (24s <= 90s)`).
* **Retrieval Quality**:
  * Evaluated using Recall@K where a retrieved source matches if it shares the identical `file_path` and has an $\text{IoU} \ge 0.05$ with the ground truth span.
  * **Docs Recall@5**: **81.0%** (exceeds the $\ge 80\%$ pass threshold).
  * **Code Recall@5**: **60.0%** (exceeds the $\ge 50\%$ pass threshold).

---

## Design Decisions & Trade-offs

1. **Object-Oriented Architecture**: Every subsystem (`ChunkAll`, `Indexer`, `BM25Retriever`, `RAGGenerator`, `Evaluator`, `RAGPipeline`, `RAGCLI`) is modeled as a class. State is encapsulated within instances rather than passed through global variables.
2. **AST-Based Chunking vs Regex**: AST parsing produces syntactically valid functions and classes, preserving variable scopes and decorators. If parsing fails, fallbacks ensure zero crashed files.
3. **BM25 over Vanilla TF-IDF**: BM25 introduces term frequency saturation and document length normalization, preventing lengthy files with repetitive terms from dominating search rankings.
4. **Strict Pydantic Validation**: Models enforce correct field types and JSON schema compliance, guaranteeing that outputs directly match grading expectations.

---

## Challenges Faced & Solutions

* **File Path Verbatim Matching**: The evaluator requires exact relative paths matching the corpus root (e.g. `data/raw/vllm-0.10.1/...`). Handled by normalizing file paths directly from `pathlib.Path` during traversal.
* **Large Source Filtering**: Ensuring chunk lengths strictly do not exceed 2000 characters to prevent moulinette invalidation.
* **Memory and Token Budgets**: Efficient tensor batching and truncation in generation to ensure smooth execution on CPU-only campus machines.
* **Edge Case Handling**: Empty queries, gibberish terms, $k=0$, and nonexistent file paths are handled gracefully with informative error messages and empty results, without unhandled Python tracebacks.

---

## Instructions & Usage

### 1. Installation
Install dependencies using `uv`:
```bash
make install
# or directly:
uv sync
```

### 2. Linting & Quality Checks
Run `flake8` and `mypy` type checks:
```bash
make lint
```

### 3. Build the Search Index
Ingest raw documents from `data/raw` and build index under `data/processed`:
```bash
uv run python -m src index --max_chunk_size 2000
```

### 4. Single-Query Search
Retrieve the top-$k$ most relevant sources for a question:
```bash
uv run python -m src search "How to configure OpenAI server?" --k 10
```

### 5. Single-Query Answer
Generate an answer from retrieved context:
```bash
uv run python -m src answer "How to configure OpenAI server?" --k 10
```

### 6. Batch Dataset Search
Process an entire dataset of questions and save results to a JSON file:
```bash
uv run python -m src search_dataset \
  --dataset_path data/public/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 7. Batch Answer Generation
Generate answers for retrieved search results:
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 8. Retrieval Evaluation
Compute Recall@K against a reference dataset:
```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/public/AnsweredQuestions/dataset_docs_public.json
```

---

## Resources & AI Usage

### References
* Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Information Retrieval.
* Hugging Face Transformers Documentation: [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)
* Pydantic V2 Documentation: [https://docs.pydantic.dev/latest/](https://docs.pydantic.dev/latest/)
* vLLM Repository: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)

### AI Usage Disclosure
In accordance with the 42 curriculum AI guidelines:
* AI tools were utilized to assist in designing OOP class hierarchies, drafting initial docstrings, refining AST-based code parsing patterns, and validating edge case coverage.
* All logic, mathematical scoring algorithms, and architectural implementations were reviewed, tested, and validated by the author.
