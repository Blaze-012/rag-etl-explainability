# RAG ETL Explainability: Technical Deep Dive

## 1. What This Project Is Doing

This project has two tightly connected goals:

1. Build a realistic ETL pipeline that normalizes ticket data from multiple systems into a unified schema.
2. Build a Retrieval-Augmented Generation (RAG) layer that explains the ETL code itself using retrieved code chunks, comments, and metadata.

The ETL side produces the data artifact. The RAG side explains how that artifact was produced.

That means the project is not just "ETL + chatbot". It is really a small lineage and explainability system:

- ETL generates the final table
- reporting checks the data quality and shape of the result
- RAG indexes the transformation code so questions can be answered from evidence

## 2. End-to-End Architecture

```mermaid
flowchart TD
    A["Raw Dataset A"] --> B["Notebook 1: ingest A"]
    C["Raw Dataset B"] --> D["Notebook 2: transform B"]
    E["Raw Dataset C"] --> F["Notebook 3: transform C"]
    B --> G["Notebook 4: unify"]
    D --> G
    F --> G
    G --> H["update_tickets()"]
    H --> I["output/final_tickets.csv"]
    I --> J["report_analysis.py"]
    B --> K["RAG ingestion"]
    D --> K
    F --> K
    G --> K
    L["src/utils.py"] --> K
    M["master.py"] --> K
    K --> N["Chunking"]
    N --> O["Embeddings"]
    O --> P["Vector search"]
    K --> Q["Metadata extraction"]
    Q --> R["Hybrid retrieval / prompt context"]
    P --> R
    R --> S["Answer generation"]
```

## 3. ETL Layer: What It Does

The ETL pipeline standardizes three different ticket-like sources into a final schema:

- `ticket_id`
- `created_date`
- `resolved_date`
- `status`
- `priority`
- `category`
- `source`
- `description`

The notebooks are intentionally explicit rather than abstract:

- `notebook_1_ingest_A.py`
  Uses surrogate lifecycle logic because dataset A has no real timestamps or status field.
- `notebook_2_transform_b.py`
  Derives priority from impact and urgency, normalizes mixed dates, and keeps ITSM context.
- `notebook_3_transform_C.py`
  Cleans customer-support text and uses rule-based fallback logic for missing priority.
- `notebook_4_unify.py`
  Applies final status and priority normalization and writes the final dataset through `update_tickets()`.

## 4. Data Evidence and Existing Visuals

The exploratory report already gives useful evidence about the output distribution and source differences.

### Priority Distribution by Source

![Priority by Source](../output/report/priority_by_source.png)

### Status Distribution by Source

![Status by Source](../output/report/status_by_source.png)

### Resolution Time by Source

![Resolution Time by Source](../output/report/resolution_time_by_source.png)

These visuals matter for RAG because they surface questions the explainer should answer well:

- Why is dataset B mostly low priority?
- Why does dataset A mostly produce `resolved` while dataset B mostly produces `closed`?
- Why do average resolution times differ so much by source?

## 5. Current RAG Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant Q as rag.qa.ask()
    participant I as ingest.py
    participant C as chunking.py
    participant E as embeddings.py
    participant V as vector_store.py
    participant M as metadata.py
    participant R as retrieval.py
    participant P as prompt.py
    participant O as OpenAI / Fallback

    U->>Q: ask("How is priority derived?")
    Q->>I: load code documents
    Q->>C: create code chunks
    Q->>E: embed chunks
    Q->>V: build vector index
    Q->>M: extract notebook metadata
    Q->>R: retrieve relevant chunks
    R-->>Q: ranked evidence
    Q->>P: build grounded prompt
    Q->>O: generate answer
    O-->>Q: answer + usage
    Q-->>U: answer + sources + evidence
```

## 6. Current Chunking Strategy

### What it does now

The current chunker is in `rag/chunking.py`.

It uses two strategies:

1. Function-level chunking when the Python file parses successfully via `ast.parse()`
2. Fixed-size fallback chunking when parsing fails

The resulting `CodeChunk` object stores:

- `chunk_id`
- `source_path`
- `source_name`
- `function_name`
- `start_line`
- `end_line`
- `text`
- `keywords`

### Why this is reasonable for a POC

For ETL explanation, function-level chunking is much better than raw fixed windows because:

- ETL logic often maps naturally to functions like `_derive_priority()` and `_normalize_status()`
- line boundaries are preserved
- evidence can be cited back to a file and function
- comments stay close to the transformation logic

### Current strengths

- Very easy to understand
- Good alignment with Python ETL modules
- Keeps citations simple
- Works well for questions like:
  - "How is priority derived?"
  - "Which notebook writes to the final table?"

### Current limitations

- It does not chunk by semantic transformation block inside large functions
- It does not understand nested lineage inside a function
- It does not attach column-level metadata per function automatically
- It does not use call graphs or dependency graphs
- The fallback fixed-size method is line-based, not syntax-aware

### How to research and improve chunking

Research directions:

- AST-aware chunking
  Break chunks by assignments, rename maps, fillna blocks, and function calls rather than whole functions.
- Column-centric chunking
  Build mini-chunks around `df["priority"]`, `df["status"]`, etc.
- Comment-aware chunking
  Keep explanatory comments attached to the exact code block they justify.
- Call-chain chunking
  Link `notebook_4_unify.py -> update_tickets()` as a compound lineage chunk.

Practical experiments:

1. Create a benchmark set of 25-50 ETL questions
2. Compare retrieval Recall@k for:
   - current function chunks
   - smaller AST blocks
   - function chunks plus column snippets
3. Inspect which strategy brings the right evidence into the top 3

Good search topics:

- "AST-based code chunking for retrieval"
- "code RAG chunking strategies"
- "lineage-aware chunking for ETL explainability"

## 7. Current Metadata Strategy

### What it does now

The current metadata extraction is in `rag/metadata.py`.

It extracts, per source file:

- input datasets
- output targets
- columns touched
- function names
- transformation clue lines

The extraction is heuristic:

- input datasets come from regex matches like `real_dataset_*.csv`
- output targets come from `table_name="..."` and `update_tickets`
- columns are extracted from `df["column"]` patterns
- transformations come from lines containing keywords like:
  - `rename`
  - `to_datetime`
  - `fillna`
  - `derive`
  - `normalize`
  - `concat`
  - `merge`

### Why this is useful

This gives a lightweight lineage layer without needing a full parser or data catalog.

For example:

- a query mentioning `priority` can be biased toward notebooks that touch `priority`
- a query about final writes can surface `notebook_4_unify.py` and `utils.py`

### Current strengths

- Simple and transparent
- Easy to debug
- Low implementation cost
- Good enough to improve ranking over pure similarity search

### Current limitations

- It is file-level metadata, not true column-level lineage
- It uses regex and keyword heuristics instead of full semantic parsing
- It cannot distinguish "creates column" vs "modifies column" vs "reads column"
- It does not build a DAG or graph of notebook dependencies
- It may over-match generic keywords like `priority` or `status`

### How to research and improve metadata

Better metadata options:

- AST-based assignment extraction
  Identify exact left-hand-side column assignments.
- Column lineage graph
  Store which columns are derived from which source fields.
- Function-level metadata
  Attach metadata to chunks, not just whole files.
- Transformation taxonomy
  Label operations like rename, filter, parse, derive, normalize, write.
- Graph storage
  Move metadata into SQLite, DuckDB, or a graph model for richer path queries.

Research questions:

1. Which metadata features most improve ranking?
2. Is file-level metadata enough, or do we need function-level metadata?
3. When does a lineage graph outperform keyword-based metadata filtering?

Good search topics:

- "column-level lineage extraction python pandas"
- "AST lineage extraction for dataframe transformations"
- "metadata-first retrieval for code RAG"

## 8. Current Retrieval Strategy

### What it does now

There are two retrieval modes in `rag/retrieval.py`:

1. `basic_retrieve()`
   - embed the query
   - run vector similarity search
   - return top-k chunks

2. `hybrid_retrieve()`
   - run vector similarity first
   - retrieve a larger candidate set
   - rerank using:
     - metadata score
     - exact keyword overlap
     - function-name matches
     - chunk keyword overlap

The final score is effectively:

`vector_score + metadata_score + keyword_boost`

### Why this works

Pure similarity search is often too weak for ETL questions because:

- column names matter a lot
- function names matter a lot
- file roles matter a lot
- exact string matches are often more important than semantic similarity

Hybrid reranking improves this by mixing:

- semantic-ish matching
- symbolic metadata
- lexical overlap

### Current strengths

- Better than vector-only retrieval for code questions
- Very transparent scoring
- Easy to debug
- Easy to tune manually

### Current limitations

- The scoring weights are hand-tuned and static
- The candidate set is still vector-first
- Metadata is used for reranking, not strict filtering
- No evaluation harness yet
- No learning-to-rank or retrieval diagnostics dashboard

### How to improve retrieval

Potential upgrades:

- metadata-first filtering before vector search
- BM25 or keyword retriever as a second retriever
- reciprocal rank fusion between vector and lexical retrieval
- separate scoring for:
  - file role
  - function relevance
  - column relevance
  - output/write relevance
- query classification
  Distinguish:
  - column lineage questions
  - notebook role questions
  - output/write questions
  - anomaly/debugging questions

Research plan:

1. Build a gold evaluation set of ETL questions and expected supporting files
2. Measure:
   - Recall@k
   - MRR
   - source-file precision
3. Compare:
   - vector-only
   - hybrid reranking
   - BM25 + hybrid
   - metadata-first filtered retrieval

Good search topics:

- "hybrid retrieval for code RAG"
- "BM25 plus embeddings retrieval"
- "reciprocal rank fusion retrieval"

## 9. Current Embedding Strategy

### What we are doing right now

The current embedding logic is in `rag/embeddings.py`.

The system prefers `sentence-transformers`, but in the current environment it is actually using:

- `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), lowercase=True)`

This means the active embedding backend today is not a neural embedding model. It is a sparse lexical representation converted into a dense normalized array for similarity scoring.

In practical terms:

- if `sentence-transformers` is installed, the code will use `all-MiniLM-L6-v2`
- if not installed, it falls back to TF-IDF

At the moment, the project has been running with the TF-IDF fallback.

### Why TF-IDF is acceptable for now

For a first-stage code explainer, TF-IDF is not unreasonable because:

- ETL questions often contain exact terms like `priority`, `status`, `update_tickets`
- code retrieval benefits a lot from literal overlap
- setup is simple and cheap
- behavior is easy to inspect

### Current limitations of TF-IDF

- Weak semantic matching
- Poor synonym handling
- Limited understanding of comments vs code semantics
- No cross-file conceptual similarity
- Large lexical dependence

### Are we storing embeddings?

Not in a full production sense.

What we store today under `output/rag/`:

- `chunks.json`
  the chunk catalog
- `metadata.json`
  extracted metadata
- `vector_manifest.json`
  a manifest of records and vector backend metadata
- `openai_usage_log.json`
  answer-generation usage

What we are **not** storing today:

- the actual numeric TF-IDF vectors
- a serialized FAISS index
- a reusable sentence-transformer embedding cache

So the current system rebuilds the vectors on each run.

## 10. Vector Store: Current State

The vector store is in `rag/vector_store.py`.

It supports:

- FAISS if installed
- numpy dot-product fallback otherwise

In the current environment, it has been running with:

- `backend = "numpy"`

That means:

- vectors are held in memory
- top-k retrieval is an in-memory dot-product score
- no FAISS index is persisted

This is fine for a tiny codebase, but it will not scale well to:

- more notebooks
- SQL + YAML + docs + DAG files
- many versions of the pipeline

## 11. When We Move Beyond the Current Embeddings, What Are the Options?

### Option A: Sentence-Transformers

Examples:

- `all-MiniLM-L6-v2`
- `bge-small-en-v1.5`
- `e5-base-v2`

Pros:

- easy local setup
- strong improvement over TF-IDF
- inexpensive to run
- no API dependency

Cons:

- still general-purpose unless tuned
- requires local model downloads

Good for:

- local development
- cheap experimentation
- offline retrieval benchmarks

### Option B: OpenAI Embeddings

Examples:

- `text-embedding-3-small`
- `text-embedding-3-large`

Pros:

- strong semantic quality
- easy API usage
- no local model management

Cons:

- API cost
- network dependency
- less transparent than local TF-IDF

Good for:

- production APIs
- consistent quality across machines
- quick iteration without local model ops

### Option C: Code-Specific Embeddings

Examples to research:

- CodeBERT-family models
- UniXcoder
- code-oriented retrieval models

Pros:

- potentially better for code syntax and identifiers

Cons:

- more setup complexity
- may need careful benchmarking
- can be overkill for a small ETL explainer

Good for:

- larger codebases
- code-search-heavy use cases
- deeper function-level retrieval

### Option D: Hybrid Lexical + Dense

This is often the most practical target architecture.

Use:

- BM25 or TF-IDF for exact terms
- dense embeddings for semantic similarity
- metadata filters for lineage awareness

This is likely the most robust direction for this project because ETL explanation depends on:

- exact column names
- exact function names
- semantic comments
- file roles and notebook lineage

## 12. How To Research Better Embeddings and Retrieval

Do not change everything at once. Use an evaluation-driven process.

### Step 1: Create a retrieval benchmark

Build a small benchmark of questions like:

- How is priority derived?
- Which transformations affect status?
- Where is `created_date` parsed?
- Which notebook writes to the final table?
- Why might `resolved_date` be null?

For each question, record:

- correct source file(s)
- correct function(s)
- ideal supporting chunk(s)

### Step 2: Compare retrievers

Compare:

- TF-IDF only
- sentence-transformers only
- metadata + TF-IDF
- metadata + dense embeddings
- metadata + BM25 + dense fusion

### Step 3: Measure retrieval quality

Track:

- Recall@k
- MRR
- whether top-1 chunk contains the right explanation block
- whether the final answer cites the right notebook

### Step 4: Tune chunking and ranking together

Embedding quality and chunking quality interact. Better embeddings do not fix bad chunk boundaries.

### Step 5: Add persistence

When the architecture stabilizes:

- persist vectors
- persist the FAISS index
- cache embeddings
- version metadata and chunks

## 13. Recommended Next Technical Upgrades

### Near-term upgrades

1. Persist numeric vectors and the FAISS index
2. Install `sentence-transformers` and benchmark against TF-IDF
3. Move metadata from file-level to function-level
4. Add a retrieval evaluation notebook or script
5. Filter candidates by metadata before vector scoring

### Medium-term upgrades

1. Add BM25 or lexical retrieval
2. Add reciprocal rank fusion
3. Build column-level lineage extraction
4. Add a question benchmark suite and regression tests
5. Version chunk and metadata artifacts by commit hash

### Longer-term upgrades

1. Represent lineage as a graph
2. Add SQL / YAML / DAG parsing if the platform grows
3. Add answer-groundedness checks
4. Add notebook-to-column provenance paths in the final answer

## 14. Bottom Line

The current system is a strong prototype because it is:

- explicit
- debuggable
- grounded in actual ETL code
- easy to extend

But technically, it is still an early-stage RAG system:

- chunking is function-based, not lineage-aware
- metadata is heuristic, not semantic
- retrieval is hand-tuned, not evaluated rigorously
- embeddings are currently lexical TF-IDF, not dense semantic vectors
- vectors are not persisted yet

That is actually a good place to be. It means the system is transparent enough to study, benchmark, and improve without becoming a black box too early.
