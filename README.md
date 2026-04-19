# RAG ETL Explainability

This project builds a small but realistic ETL platform and a lightweight Retrieval-Augmented Generation (RAG) system for explaining how ticket data is transformed.

The ETL layer normalizes multiple ticketing datasets into a unified schema, while the RAG layer indexes the pipeline code itself so questions like these can be answered from retrieved evidence:

- How is priority derived?
- Which transformations affect status?
- Why might a row have value X?
- Which notebook writes to the final table?

## Documentation

The project currently includes the following primary documentation:

- [README.md](./README.md)
  Project overview, setup, and usage
- [docs/TECHNICAL_DEEP_DIVE.md](./docs/TECHNICAL_DEEP_DIVE.md)
  Detailed technical explanation of the ETL and RAG architecture, chunking, metadata, retrieval, embeddings, storage, and future improvement options

## Project Structure

```text
rag-etl-poc/
|-- data/
|   `-- raw/
|-- docs/
|   `-- TECHNICAL_DEEP_DIVE.md
|-- notebooks/
|   |-- notebook_1_ingest_A.py
|   |-- notebook_2_transform_b.py
|   |-- notebook_3_transform_C.py
|   `-- notebook_4_unify.py
|-- rag/
|   |-- ingest.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retrieval.py
|   |-- metadata.py
|   |-- prompt.py
|   |-- secrets.py
|   |-- usage.py
|   `-- qa.py
|-- rag_langchain/
|   |-- loaders.py
|   |-- splitters.py
|   |-- embeddings.py
|   |-- vectorstore.py
|   |-- metadata.py
|   |-- chains.py
|   |-- usage.py
|   `-- qa.py
|-- secrets/
|   `-- openai.secrets.example.json
|-- src/
|   `-- utils.py
|-- master.py
|-- report_analysis.py
`-- requirements.txt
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
- `rag/embeddings.py`: uses LangChain `OpenAIEmbeddings` for retrieval vectors and falls back to local TF-IDF only when the API key or network is unavailable
- `rag/vector_store.py`: uses LangChain FAISS for local vector indexing and similarity search
- `rag/metadata.py`: extracts notebook metadata such as input datasets, columns touched, and key transformations
- `rag/retrieval.py`: supports both baseline vector retrieval and metadata-aware hybrid ranking
- `rag/prompt.py`: builds grounded prompts for answer generation
- `rag/secrets.py`: loads local OpenAI secrets from an ignored secrets file
- `rag/usage.py`: tracks per-run OpenAI token usage and estimated cost
- `rag/qa.py`: exposes the `ask()` interface and CLI using LangChain `ChatOpenAI` for grounded answer generation

## LangChain-Native RAG

The project also includes a separate `rag_langchain/` implementation that keeps the original `rag/` code untouched while using LangChain-native building blocks end to end:

- LangChain `TextLoader` for source-code document loading
- `PythonCodeTextSplitter` for code-aware chunking
- `OpenAIEmbeddings` for retrieval embeddings
- LangChain FAISS for local vector search
- `ChatPromptTemplate`, LCEL runnables, and `ChatOpenAI` for answer generation

Run it with:

```powershell
.\.venv\Scripts\python -m rag_langchain.qa "How is priority derived?" --top-k 3
```

## Environment Setup

The project now has a validated local virtual environment workflow. This is the recommended way to run the code because it isolates the sentence-transformers and FAISS stack from your global Python environment.

### 1. Create the virtual environment

```powershell
python -m venv .venv
```

### 2. Activate it

```powershell
.\.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Use the venv Python for all project commands

```powershell
.\.venv\Scripts\python -m rag.qa "How is priority derived?"
```

This is especially important for vector retrieval and OpenAI-backed generation. The recommended stack in the project venv is:

- `langchain`
- `langchain-openai`
- `faiss`
- `openai`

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
.\.venv\Scripts\python -m rag.qa "How is priority derived?"
```

### 4. Hybrid RAG query

```powershell
.\.venv\Scripts\python -m rag.qa "Which notebook writes to the final table?" --hybrid
```

### 5. Raw JSON output

```powershell
.\.venv\Scripts\python -m rag.qa "Which transformations affect status?" --hybrid --json
```

## OpenAI Secrets and Usage

The project supports local OpenAI-backed answer generation without storing secrets in Git.

### Local secrets file

Create:

```text
secrets/openai.secrets.json
```

Use the checked-in template:

```text
secrets/openai.secrets.example.json
```

This local file is ignored by Git.

### What it stores

- `api_key`
- `model`
- `embedding_model`
- `currency`
- `starting_credit`
- per-million-token pricing used for local cost estimation

### Runtime behavior

After each RAG run, the terminal prints:

- whether OpenAI was called successfully
- input / output / total tokens
- estimated cost of the run
- estimated remaining balance based on the locally configured starting credit

These usage logs are written to:

```text
output/rag/openai_usage_log.json
```

## Data Note

The code expects raw CSVs to be placed under `data/raw/`. Those files are intentionally ignored in Git because they come from external sources and can be large.

## Requirements

The project dependency list is stored in:

- [requirements.txt](./requirements.txt)

It includes:

- ETL and reporting dependencies
- OpenAI client support
- LangChain core packages
- LangChain OpenAI integration
- FAISS

The requirements file is intended to support the clean project-local `.venv` workflow described above.

## Current State

- ETL pipeline implemented and runnable
- Exploratory report implemented
- RAG ingestion, chunking, metadata extraction, retrieval, prompt building, and CLI interface implemented
- Separate LangChain-native RAG implementation added under `rag_langchain/`
- Local fallbacks included when FAISS or OpenAI are not available
- Project-local secrets loading and OpenAI usage tracking implemented
- Technical deep-dive documentation added
- Clean `.venv` workflow validated for LangChain + OpenAI + FAISS

## Next Steps

- Add Pydantic models for RAG inputs, retrieved evidence, metadata context, usage summaries, and final answers. This will make the interface easier to validate, test, and expose later through an API without changing the core retrieval logic.
