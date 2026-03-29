# RAG ETL Explainability

This project builds a small but realistic ETL platform and a lightweight Retrieval-Augmented Generation (RAG) system for explaining how ticket data is transformed.

The ETL layer normalizes multiple ticketing datasets into a unified schema, while the RAG layer indexes the pipeline code itself so questions like these can be answered from retrieved evidence:

- How is priority derived?
- Which transformations affect status?
- Why might a row have value X?
- Which notebook writes to the final table?

## Project Structure

```text
rag-etl-poc/
├── data/
│   └── raw/
├── notebooks/
│   ├── notebook_1_ingest_A.py
│   ├── notebook_2_transform_b.py
│   ├── notebook_3_transform_C.py
│   └── notebook_4_unify.py
├── rag/
│   ├── ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── metadata.py
│   ├── prompt.py
│   └── qa.py
├── src/
│   └── utils.py
├── master.py
└── report_analysis.py
```

## ETL Flow

1. `notebook_1_ingest_A.py`
   Loads dataset A, profiles the schema, renames fields, and applies documented surrogate lifecycle logic where the source lacks real timestamps/status.

2. `notebook_2_transform_b.py`
   Loads dataset B, parses mixed date formats, derives priority from impact and urgency, and normalizes operational fields.

3. `notebook_3_transform_C.py`
   Loads dataset C, cleans narrative ticket text, applies priority fallback rules, and standardizes customer-support fields.

4. `notebook_4_unify.py`
   Concatenates the three transformed datasets, applies final normalization, and writes the final unified ticket table through `src/utils.py`.

## Reporting

`report_analysis.py` generates a terminal-friendly exploratory data report and saves plots and quality summaries under `output/report/`.

## RAG Design

The RAG stack is intentionally modular and transparent:

- `rag/ingest.py`: loads ETL code files as source documents
- `rag/chunking.py`: creates function-level or fallback code chunks
- `rag/embeddings.py`: uses sentence-transformers when available, otherwise falls back to local TF-IDF embeddings
- `rag/vector_store.py`: uses FAISS when available, otherwise falls back to a local numpy similarity search
- `rag/metadata.py`: extracts notebook metadata such as input datasets, columns touched, and key transformations
- `rag/retrieval.py`: supports both baseline vector retrieval and metadata-aware hybrid ranking
- `rag/prompt.py`: builds grounded prompts for answer generation
- `rag/qa.py`: exposes the `ask()` interface and CLI

## How To Run

### 1. ETL pipeline

```powershell
python master.py
```

### 2. Exploratory report

```powershell
python report_analysis.py
```

### 3. Basic RAG query

```powershell
python -m rag.qa "How is priority derived?"
```

### 4. Hybrid RAG query

```powershell
python -m rag.qa "Which notebook writes to the final table?" --hybrid
```

### 5. Raw JSON output

```powershell
python -m rag.qa "Which transformations affect status?" --hybrid --json
```

## Data Note

The code expects raw CSVs to be placed under `data/raw/`. Those files are intentionally ignored in Git because they come from external sources and can be large.

## Current State

- ETL pipeline implemented and runnable
- Exploratory report implemented
- RAG ingestion, chunking, metadata extraction, retrieval, prompt building, and CLI interface implemented
- Local fallbacks included when FAISS, sentence-transformers, or OpenAI are not installed
