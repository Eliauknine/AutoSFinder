# AutoSFinder

> **Auto**mated **S**ensitive **F**unction **Finder** — RAG-Enhanced LLM + CodeQL Data-Flow Analysis for C/C++ Libraries

A framework that combines **Retrieval-Augmented Generation** (RAG) with Large Language Models and CodeQL static analysis to automatically identify security-sensitive functions, construct taint analysis specifications, and detect vulnerabilities in C/C++ open-source libraries.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
  - [Phase 0: Offline Knowledge Base Construction](#phase-0-offline-knowledge-base-construction)
  - [Phase 1: RAG-Enhanced Sensitive Function Extraction](#phase-1-rag-enhanced-sensitive-function-extraction)
  - [Stage 2: Taint Specification Generation](#stage-2-taint-specification-generation)
  - [Stage 3: Vulnerability Detection](#stage-3-vulnerability-detection)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
- [Usage Guide](#usage-guide)
  - [Quick Start: RAG Pipeline](#quick-start-rag-pipeline)
  - [Legacy Doc-Based Pipeline](#legacy-doc-based-pipeline)
  - [Knowledge Base Maintenance](#knowledge-base-maintenance)
  - [Utility Functions](#utility-functions)
- [Module Reference](#module-reference)
  - [`src/rag/` — RAG Pipeline (NEW)](#srcrag----rag-pipeline-new)
  - [`src/llm/` — LLM Integration](#srcllm----llm-integration)
  - [`src/stage1_extract/` — Function Extraction](#srcstage1_extract----function-extraction)
  - [`src/stage2_specification/` — Specification Generation](#srcstage2_specification----specification-generation)
  - [`src/codeql/` — CodeQL Integration](#srccodeql----codeql-integration)
  - [`src/utils/` — Shared Utilities](#srcutils----shared-utilities)
- [Data Formats](#data-formats)
- [Supported Target Projects](#supported-target-projects)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---

## Overview

Traditional taint analysis faces two significant challenges:

1. **Sensitive functions are hard to identify** — manually labeling which functions act as data sources, sinks, or propagation points is labor-intensive and error-prone.
2. **LLM-generated specifications have accuracy gaps** — raw GPT outputs often contain formatting errors, hallucinated function names, and incorrect parameter mappings.

AutoSFinder addresses both problems by integrating **RAG-enhanced semantic understanding** with **CodeQL's precise data-flow analysis**. The key innovation is the combination of:

- An **offline sensitive function knowledge base** built from known vulnerable functions (code bodies + developer documentation), with semantic abstraction and vector embedding
- **LangChain-based RAG pipeline** that retrieves Top-K semantically similar sensitive function knowledge from the knowledge base
- **Knowledge-enhanced LLM reasoning** that judges each target function's sensitivity with retrieved context
- **CodeQL taint analysis** that applies generated data-flow models to detect vulnerabilities

**Supported target libraries:** ImageMagick, LibRaw, LibTIFF, WolfSSL

---

## System Architecture

The system operates in **two phases** (offline and online) across **three stages**:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           OFFLINE PHASE                                       │
│                                                                               │
│  Groundtruth Data ─┬─→ Doc Semantic ─→ Abstract ─→ Embed ─┐                   │
│  (function_name,   │   Extraction                            │                   │
│   file_name,       │                                          ├─→ Elasticsearch │
│   code_dir)        ├─→ Code Behavior ─→ Abstract ─→ Embed ─┘   Knowledge Base  │
│                       Semantic Extraction                                       │
└──────────────────────────────────────────────────────────────────────────────┘
                                          │
┌─────────────────────────────────────────┼──────────────────────────────────────┐
│                           ONLINE PHASE  │                                      │
│                                          │                                      │
│  Target Project ──→ Parse ──→ Query ──→ Retrieve ──→ LLM ──→ Stage 2 ──→      │
│  (source code)      Functions  Builder   Top-K        Judge   Spec Gen    CodeQL│
│                                        Knowledge                          Detect│
│                                          │                                      │
│  ┌── Stage 1 (RAG) ──────────────────┐  │  ┌── Stage 2 ──┐  ┌── Stage 3 ──┐  │
│  │ LangChain RunnableSequence Chain:  │  │  │ GPT + QL    │  │ CodeQL      │  │
│  │ parse → query → retrieve → judge   │  │  │ YAML models │  │ SARIF/CSV   │  │
│  └────────────────────────────────────┘  │  └─────────────┘  └─────────────┘  │
│                                          │                                      │
│  ┌── Knowledge Maintenance (dynamic) ──┐│                                      │
│  │ S = 0.4*Cstatic + 0.6*Cllm          ││                                      │
│  │ S>0.85 → auto-add │ 0.6-0.85 →      ││                                      │
│  │ buffer │ <0.6 → filter              ││                                      │
│  └──────────────────────────────────────┘│                                      │
└──────────────────────────────────────────┴─────────────────────────────────────┘
```

### Phase 0: Offline Knowledge Base Construction

Before the main pipeline runs, an **offline knowledge base** of known sensitive functions is built:

1. **Document Semantic Extraction** — LLM extracts functional intent from developer docs, focusing on: permission checks, encryption operations, resource interactions, untrusted input handling
2. **Code Behavior Semantic Extraction** — LLM extracts behavioral features from function definition bodies: security-sensitive API calls, conditional checks, state modifications, data flow patterns, memory/IO operations
3. **Semantic Abstraction** — Concrete details (variable names, local helpers, specific API names) are mapped to generic behavioral patterns, so knowledge remains reusable across different projects and coding styles
4. **Fusion** — Code and doc semantics are matched by function name and merged into combined multi-view representations
5. **Vector Embedding** — Abstracted semantic texts are embedded into dense vectors (384-dim, all-MiniLM-L6-v2 or OpenAI)
6. **Storage** — Vectors and metadata are stored in **Elasticsearch** with kNN cosine similarity support

**Key module:** [`src/rag/knowledge_base.py`](src/rag/knowledge_base.py)

### Phase 1: RAG-Enhanced Sensitive Function Extraction

The core innovation — combining retrieval with LLM reasoning:

1. **Project Parsing** — Exhaustively parses all C/C++ source files to extract every function's name and complete definition body (no pre-filtering)
2. **Query Building** — LLM generates a lightweight functional summary for each function, then combines it with the function name and key code snippets into a retrieval query
3. **Knowledge Retrieval** — Each query is embedded and a kNN search against the Elasticsearch knowledge base returns the Top-3 most semantically similar known sensitive function entries
4. **LLM Judgment** — The function code is fed into the LLM together with the Top-3 retrieved knowledge entries. The LLM performs multi-level semantic alignment, compares behavioral patterns, and outputs a structured sensitivity judgment with reasoning

The entire process is orchestrated as a **LangChain `RunnableSequence` chain** using the `|` operator:

```python
chain = (
    parse_source        # Step 1: Extract function definitions
    | build_queries     # Step 2: LLM-generated retrieval queries
    | retrieve_knowledge # Step 3: ES kNN vector search
    | llm_judge          # Step 4: Knowledge-enhanced LLM judgment
    | knowledge_maintain # Step 5: Dynamic KB maintenance (optional)
)
```

The chain supports `.invoke()`, `.batch()`, `.ainvoke()`, `.stream()`, and `.get_graph()` (chain visualization).

**Key module:** [`src/rag/langchain_pipeline.py`](src/rag/langchain_pipeline.py)

### Stage 2: Taint Specification Generation

**Goal:** Generate CodeQL-compatible data-flow model specifications (sourceModel, sinkModel, summaryModel) with accurate parameter mappings.

**Input:** Sensitivity results from Phase 1 (CSV or `SensitivityResult` objects).

**Process:**
1. Sensitive functions are deduplicated by name
2. Each function is embedded into the `STAGE2_TAINT_SPEC` prompt, which instructs GPT to classify the function and fill in precise data-flow parameter positions
3. GPT outputs YAML data lines, which are classified by model type
4. Three YAML files are generated: `{project}_source.yml`, `{project}_sink.yml`, `{project}_summary.yml`

**Key module:** [`src/stage2_specification/spec_generator.py`](src/stage2_specification/spec_generator.py)

### Stage 3: Vulnerability Detection

**Goal:** Apply generated taint specifications through CodeQL and evaluate detection capability.

**Process:**
1. Generated YAML models are integrated into CodeQL's model packs
2. CodeQL queries are executed against project databases
3. Results are collected as SARIF files and parsed
4. Summary statistics are computed for evaluation

**Key modules:** [`src/codeql/runner.py`](src/codeql/runner.py), [`src/utils/sarif_utils.py`](src/utils/sarif_utils.py)

### Dynamic Knowledge Base Maintenance

The system implements closed-loop quality control (Section 4.3.4):

- **Weighted Scoring:** `S = 0.4 × C_static + 0.6 × C_llm`
- **Auto-add:** `S > 0.85` → directly indexed into ES knowledge base
- **Buffer:** `0.6 ≤ S ≤ 0.85` → written to review CSV for manual confirmation
- **Filter:** `S < 0.6` → rejected as noise

This prevents "echo chamber" effects by combining static code analysis signals with LLM reasoning confidence.

**Key module:** [`src/rag/knowledge_maintainer.py`](src/rag/knowledge_maintainer.py)

---

## Project Structure

```
AutoSFinder/
│
├── src/                                   # Core Python source code
│   ├── __init__.py                        # Package marker
│   ├── config.py                          # Centralized configuration
│   │
│   ├── rag/                               # ★ RAG pipeline (NEW)
│   │   ├── __init__.py                    # Public API exports
│   │   ├── embedder.py                    # Embedding model (sentence-transformers / OpenAI)
│   │   ├── retriever.py                   # Elasticsearch kNN vector search
│   │   ├── knowledge_base.py              # Offline KB builder (Phase 0)
│   │   ├── project_parser.py              # C/C++ function definition extraction
│   │   ├── query_builder.py               # LLM-enhanced retrieval query generation
│   │   ├── sensitive_extractor.py         # RAG-enhanced sensitivity judgment
│   │   ├── knowledge_maintainer.py        # Dynamic KB maintenance (weighted scoring)
│   │   └── langchain_pipeline.py          # LangChain RunnableSequence orchestration
│   │
│   ├── llm/                               # Large Language Model integration
│   │   ├── __init__.py
│   │   ├── client.py                      # OpenAI API wrapper
│   │   └── prompts.py                     # All prompt templates (10 total)
│   │
│   ├── codeql/                            # CodeQL integration layer
│   │   ├── __init__.py
│   │   ├── queries.py                     # QL query templates + target function predicates
│   │   ├── runner.py                      # Query execution (single, batch, multi-DB)
│   │   └── yaml_builder.py                # YAML model file generation & modification
│   │
│   ├── stage1_extract/                    # Stage 1: Function Extraction
│   │   ├── __init__.py
│   │   └── extractor.py                   # Doc-based + RAG-based extraction entry points
│   │
│   ├── stage2_specification/              # Stage 2: Taint Specification Gen
│   │   ├── __init__.py
│   │   ├── spec_generator.py              # GPT-based YAML spec generation
│   │   └── ql_generator.py                # CodeQL query file generation
│   │
│   ├── stage3_detect/                     # Stage 3: Detection
│   │   └── __init__.py
│   │
│   └── utils/                             # Shared utility modules
│       ├── __init__.py
│       ├── csv_utils.py                   # CSV dedup, merge, filter, statistics
│       └── sarif_utils.py                 # SARIF parsing & result aggregation
│
├── config/                                # Configuration files
│   ├── models/                            # CodeQL data-flow model YAML files
│   └── templates/                         # QL template files
│
├── data/                                  # Data files
│   ├── function_names/                    # Function name lists per library
│   ├── groundtruths/                      # Ground truth datasets
│   ├── input_docs/                        # Input documentation CSVs
│   ├── docs/                              # Reference documentation
│   ├── results/                           # Pipeline output (stage1/stage2/stage3)
│   └── kb_buffer/                         # KB maintenance review buffer
│
├── queries/                               # Generated CodeQL query files
├── scripts/                               # Standalone utility scripts (legacy)
├── legacy/                                # R1/R2/R3 iteration code (preserved)
├── third_party/                           # Third-party source code
│
├── .env.example                           # Environment variable template
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

---

## Installation & Setup

### Prerequisites

| Component | Required For | Notes |
|-----------|-------------|-------|
| Python 3.8+ | All stages | |
| CodeQL CLI | Stages 2 & 3 | [github/github-codeql](https://github.com/github/codeql) |
| CodeQL C/C++ libraries | Stages 2 & 3 | Included with CodeQL repository |
| CodeQL databases | Stages 2 & 3 | One per target project (pre-built) |
| OpenAI API access | All LLM calls | Or any compatible API endpoint |
| **Elasticsearch 8.x** | RAG knowledge base | Vector storage + kNN search |
| **sentence-transformers** | RAG embedding | Or use OpenAI embeddings |

### Installation

```bash
# 1. Navigate to the project directory
cd AutoSFinder

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install and start Elasticsearch (macOS)
brew install elasticsearch
elasticsearch

# Or with Docker:
# docker run -d -p 9200:9200 -e "discovery.type=single-node" elasticsearch:8.12.0

# 4. Create your environment configuration
cp .env.example .env

# 5. Edit .env with your actual values
#    - Set your OpenAI API key
#    - Set CodeQL CLI and database paths
#    - Configure Elasticsearch host
```

### Configuration

All configuration is managed through environment variables and centralized in [`src/config.py`](src/config.py).

**Core Environment Variables (`.env`):**

```bash
# CodeQL
CODEQL_CLI=/path/to/codeql
CODEQL_DB_DIR=/path/to/codeql-databases
CODEQL_REPO_DIR=/path/to/codeql-repo

# OpenAI / LLM
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
OPENAI_BASE_URL=https://api.openai.com/v1/
LLM_MODEL=gpt-3.5-turbo

# Elasticsearch
ES_HOST=http://localhost:9200
ES_INDEX=sensitive_functions

# Embedding
EMBEDDING_PROVIDER=sentence-transformers   # or "openai"
EMBEDDING_MODEL=all-MiniLM-L6-v2

# RAG
RAG_TOP_K=3

# Knowledge Base Maintenance (optional tuning)
# KB_WEIGHT_STATIC=0.4
# KB_WEIGHT_LLM=0.6
# KB_THRESHOLD_AUTO=0.85
# KB_THRESHOLD_FILTER=0.6
```

**CodeQL Database Naming:**

| Project | Database Directory | Config Key |
|---------|-------------------|-------------|
| ImageMagick | `ImageMagick` | `imagemagick` |
| LibRaw | `libraw-db` | `libraw` |
| LibTIFF | `libtiff-db` | `libtiff` |
| WolfSSL | `wolfssl-db` | `wolfssl` |

---

## Usage Guide

### Quick Start: RAG Pipeline

The recommended way to run Stage 1 using the new RAG-enhanced pipeline:

```python
from src.rag import RAGPipeline, KnowledgeBaseBuilder

# ===== Phase 0: Build the offline knowledge base =====
embedder = EmbeddingModel()
retriever = ElasticsearchRetriever()
builder = KnowledgeBaseBuilder(embedder, retriever, model="gpt-4o-mini")

builder.build(
    input_csv="data/groundtruths/imagemagick_functions_gt.csv",
    source_code_dir="third_party/ImageMagick-7.0.1-0/",
    doc_csv="data/input_docs/imagemagick_doc_input.csv",
    project="ImageMagick",
)

# ===== Phase 1: RAG-enhanced sensitive function extraction =====
pipeline = RAGPipeline(model="gpt-4o-mini")
results = pipeline.run(
    target_source_dir="/path/to/target/project/src",
    enable_maintenance=True,
)

# Save results for Stage 2 consumption
summary_csv = pipeline.save_results(results, "data/results/stage1/myproject/")

# ===== Stage 2: Generate taint specifications from RAG results =====
from src.stage2_specification.spec_generator import generate_specifications_from_results

source_yml, sink_yml, summary_yml = generate_specifications_from_results(
    sensitivity_results=pipeline.filter_sensitive(results),
    output_dir="data/results/stage2/myproject",
    project="MyProject",
)

# ===== Stage 3: Run CodeQL with generated models =====
from src.codeql.runner import CodeQLRunner

runner = CodeQLRunner(db_name="ImageMagick", output_root="data/results/stage3")
runner.run_query_sarif(
    query_path="config/templates/cpp-lgtm-ql.txt",
    output_path="data/results/stage3/results.sarif",
    model_pack="config/models",
)
```

### Working with the LangChain Chain

```python
from src.rag import RAGPipeline

pipeline = RAGPipeline()

# Build the chain
chain = pipeline.build_chain(enable_maintenance=False)

# Single invocation
output = chain.invoke({"source_dir": "/path/to/project"})
results = output["results"]

# Batch: multiple projects
outputs = chain.batch([
    {"source_dir": "/path/to/project1"},
    {"source_dir": "/path/to/project2"},
])

# Visualize the chain
graph = chain.get_graph()
print(graph.draw_ascii())

# Async invocation
results = await chain.ainvoke({"source_dir": "/path/to/project"})
```

### Legacy Doc-Based Pipeline

The original documentation-based extraction is still supported:

```python
from src.stage1_extract.extractor import extract_functions_from_docs
from src.stage2_specification.spec_generator import generate_specifications

# ===== Stage 1: Extract functions from docs (legacy) =====
summary_csv = extract_functions_from_docs(
    input_csv="data/input_docs/imagemagick_doc_input.csv",
    output_dir="data/results/stage1/imagemagick",
    model="gpt-3.5-turbo"
)

# ===== Stage 2: Generate taint specifications =====
source_yml, sink_yml, summary_yml = generate_specifications(
    csv_path=summary_csv,
    output_dir="data/results/stage2/imagemagick",
    project="ImageMagick",
    model="gpt-4o-mini"
)
```

### Knowledge Base Maintenance

```python
from src.rag import KnowledgeMaintainer

maintainer = KnowledgeMaintainer(retriever=retriever, embedder=embedder)

# Process results with weighted scoring
maint_results = maintainer.maintain(results)

print(f"Auto-added: {len(maint_results['auto_added'])}")
print(f"Buffered for review: {len(maint_results['buffered'])}")
print(f"Filtered out: {len(maint_results['filtered'])}")

# Review buffer: data/kb_buffer/buffer_review_*.csv
```

### Utility Functions

**CSV Operations:**

```python
from src.utils.csv_utils import deduplicate_and_filter, merge_csvs, count_csv_files, compute_is_present_sum

deduplicate_and_filter(
    input_csv="data/results/stage1/vulnerable_functions_summary.csv",
    output_csv="data/results/stage1/filtered_taint_functions.csv",
    groundtruth_csv="data/groundtruths/imagemagick_functions_gt.csv"
)
```

**SARIF Processing:**

```python
from src.utils.sarif_utils import batch_process_sarif, generate_summary_csv

batch_process_sarif(
    sarif_dir="data/results/stage3/imagemagick",
    function_csv="data/groundtruths/imagemagick_functions_gt.csv",
    output_dir="data/results/stage3/sarif_parsed"
)
generate_summary_csv(
    result_dir="data/results/stage3/sarif_parsed",
    output_path="data/results/stage3/summary.csv",
)
```

---

## Module Reference

### `src/rag/` — RAG Pipeline (NEW)

| Module | Class/Function | Purpose |
|--------|---------------|---------|
| `embedder.py` | `EmbeddingModel` | Text vectorization (sentence-transformers or OpenAI) |
| `retriever.py` | `ElasticsearchRetriever` | ES kNN vector search, index management |
| `knowledge_base.py` | `KnowledgeBaseBuilder` | Offline KB construction: doc+code semantic extraction → abstraction → embedding → ES storage |
| `project_parser.py` | `parse_project()` | Regex-based C/C++ function definition extraction from source |
| `query_builder.py` | `QueryBuilder` | LLM-enhanced retrieval query: function name + summary + code snippet |
| `sensitive_extractor.py` | `RAGSensitiveExtractor`, `SensitivityResult` | RAG-enhanced sensitivity judgment with knowledge context |
| `knowledge_maintainer.py` | `KnowledgeMaintainer`, `CStaticComputer` | Weighted scoring S=0.4Cs+0.6Cm, tiered handling |
| `langchain_pipeline.py` | `RAGPipeline` | LangChain `RunnableSequence` chain orchestration |

### `src/llm/` — LLM Integration

**`client.py`** — OpenAI API wrapper:

```python
from src.llm.client import chat

response = chat(
    messages=[{"role": "user", "content": "Analyze this function..."}],
    model="gpt-4o-mini",
    temperature=0.2,
    max_tokens=1000,
    response_format={"type": "json_object"}  # Force JSON mode
)
```

**`prompts.py`** — 10 prompt templates:

| Template | Phase | Purpose |
|----------|-------|---------|
| `STAGE1_EXTRACT_FUNCTIONS` | Legacy Stage 1 | Extract function names + taint roles from docs |
| `STAGE2_TAINT_SPEC` | Stage 2 | Generate CodeQL model specs |
| `STAGE2_EXTRACT_FUNC_NAMES` | Stage 2 (alt) | Simple function name extraction |
| `KB_DOC_SEMANTIC_EXTRACT` | Phase 0 | Extract functional intent from dev docs |
| `KB_CODE_SEMANTIC_EXTRACT` | Phase 0 | Extract behavioral features from code |
| `KB_SEMANTIC_ABSTRACTION` | Phase 0 | Abstract concrete details → generic patterns |
| `QUERY_SUMMARY_GENERATE` | Phase 1 | LLM-generated function summary for retrieval |
| `RAG_SENSITIVITY_JUDGE` | Phase 1 | Knowledge-enhanced sensitivity classification |

### `src/stage1_extract/` — Function Extraction

| Function | Purpose |
|----------|---------|
| `extract_functions_from_docs()` | Legacy: Extract sensitive functions from documentation CSVs |
| `extract_functions_with_rag()` | NEW: RAG-enhanced extraction from target source code |

### `src/stage2_specification/` — Specification Generation

| Function | Purpose |
|----------|---------|
| `generate_specifications()` | Generate YAML specs from CSV input |
| `generate_specifications_from_results()` | NEW: Generate YAML specs directly from `SensitivityResult` list |
| `generate_from_file()` | Generate `.ql` query files from function name list |

### `src/codeql/` — CodeQL Integration

| Class | Purpose |
|-------|---------|
| `CodeQLRunner` | Run single `.ql` or `.qls` queries |
| `BatchRunner` | Run all `.ql` files in a directory |
| `MultiDBRunner` | Run queries across multiple databases |
| `generate_yaml_from_csv()` | Build YAML models from CSV |
| `modify_yaml_file()` | Post-process YAML files |

### `src/utils/` — Shared Utilities

| Module | Functions |
|--------|-----------|
| `csv_utils.py` | `deduplicate_and_filter`, `merge_csvs`, `count_csv_files`, `compute_is_present_sum` |
| `sarif_utils.py` | `load_function_names`, `batch_process_sarif`, `generate_summary_csv` |

---

## Data Formats

### Phase 1 Output: Sensitivity Result CSV

```csv
function_name,taint_role,is_sensitive,confidence_score,reasoning
TIFFOpen,Source,True,0.92,"Opens TIFF files, reads headers..."
safe_adjust,None,False,0.15,"Performs arithmetic only..."
```

### Stage 2 Output: CodeQL Model YAML

```yaml
extensions:
  - addsTo:
      pack: codeql/cpp-all
      extensible: sourceModel
    data:
      - ["", "", false, "TIFFOpen", "", "", "Argument[*0]", "local", "manual"]
  - addsTo:
      pack: codeql/cpp-all
      extensible: sinkModel
    data:
      - ["", "", false, "TIFFClose", "", "", "Argument[*0]", "remote-sink", "manual"]
```

---

## Supported Target Projects

| Project | Language | Description | Tracked Functions |
|---------|----------|-------------|-------------------|
| **ImageMagick** | C | Image processing and conversion library | 500+ |
| **LibRaw** | C++ | Raw image format decoding library | 250+ |
| **LibTIFF** | C | TIFF image format library | 80+ |
| **WolfSSL** | C | Embedded TLS/SSL cryptographic library | 200+ |

---

## Troubleshooting

### Elasticsearch

**"Cannot connect to Elasticsearch"**
```bash
curl localhost:9200                 # Check if ES is running
brew services start elasticsearch   # Start ES (macOS)
# Or: docker run -d -p 9200:9200 elasticsearch:8.12.0
```

**"ConnectionError" during retrieval — ES not installed**
```bash
brew install elasticsearch
pip install elasticsearch
```

### Embedding

**"No module named 'sentence_transformers'"**
```bash
pip install sentence-transformers>=2.7.0
```
First load will download the model (~80MB for `all-MiniLM-L6-v2`).

### LLM / GPT Issues

**"API key not set"**
```bash
echo $OPENAI_API_KEY
source .env
export OPENAI_API_KEY="sk-xxx"
```

**Rate limiting** — The pipeline includes `time.sleep(0.3)` between calls. For large projects, use `gpt-3.5-turbo` (cheaper, faster) for Stage 1 and reserve `gpt-4o-mini` for higher-precision tasks.

### CodeQL Issues

**"CodeQL CLI not found"** — Verify `which codeql` and update `CODEQL_CLI` in `.env`.

**"Database not found"** — Run `codeql database list` and verify database directory matches `CODEQL_DATABASES` in `config.py`.

---

## Contributing

To add support for a new target library:

1. **Knowledge Base**: Add groundtruth CSV to `data/groundtruths/` and (optionally) doc CSV to `data/input_docs/`
2. **Database**: Add mapping to `src/config.py` → `CODEQL_DATABASES` and `PROJECTS`
3. **Build KB**: Run `KnowledgeBaseBuilder.build()` to populate ES index
4. **Run RAG pipeline**: `RAGPipeline.run(target_source_dir)` for extraction
5. **Stage 2**: `generate_specifications_from_results()` for YAML models
6. **Stage 3**: CodeQL query execution and SARIF evaluation
6. **Queries**: Add target function predicates to `src/codeql/queries.py` and generate `.ql` files
