# LangChain-Native RAG

This folder contains a separate LangChain-native implementation of the ETL explainability RAG system. It does not modify or replace the existing `rag/` implementation.

## What This Version Uses

- `TextLoader` to load ETL code files as LangChain `Document` objects
- `PythonCodeTextSplitter` to create retrieval chunks from Python code
- `OpenAIEmbeddings` as the primary embedding model
- LangChain `FAISS` as the local vector store
- `ChatPromptTemplate` for the grounded answer prompt
- LCEL runnables for retrieval, context formatting, metadata injection, and answer generation
- `ChatOpenAI` for final answer synthesis

## Run

```powershell
D:\Tickets_RAG\rag-etl-poc\.venv\Scripts\python -m rag_langchain.qa "How is priority derived?" --top-k 3
```

## Runtime Behavior

The primary path uses OpenAI embeddings and LangChain FAISS. If OpenAI embeddings cannot connect, the system falls back to a LangChain-compatible local TF-IDF embedding class so retrieval remains usable during offline development.

Outputs are written to:

```text
output/rag_langchain/
```

