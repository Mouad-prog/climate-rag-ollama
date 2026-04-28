# RAG IPCC (Ollama + LangChain)

This project builds a local Retrieval-Augmented Generation (RAG) app on top of IPCC AR6 PDFs.

## Architecture

1. **Ingestion (`ingest.py`)**: extracts PDF text and creates JSON chunks in `chunks/`.
2. **Embeddings (`embeddings.py`)**: embeds chunks with Ollama and writes a Chroma index in `vectordb/`.
3. **Backend (`app.py`)**: FastAPI endpoint `/ask` to answer questions and return sources.
4. **Frontend (`ui_streamlit.py`)**: Streamlit UI to query the backend.

## Project structure

```text
data/               # IPCC PDFs
chunks/             # generated chunks (created after ingest)
vectordb/           # generated vector DB (created after embeddings)
config.py
ingest.py
embeddings.py
rag_engine.py
app.py
ui_streamlit.py
requirements.txt
```

## Prerequisites

- Python 3.10+
- Ollama installed
- Local models:
  - `nomic-embed-text:latest`
  - `llama3.2:latest`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

## Run pipeline

```powershell
python ingest.py --data-dir data --chunks-dir chunks
python embeddings.py --chunks-dir chunks --vectordb-dir vectordb --reset
```

## Start backend

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Test backend quickly

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/ask" `
  -ContentType "application/json" `
  -Body '{"question":"Quels sont les principaux risques climatiques cites dans l AR6 ?"}'
```

## Start frontend

```powershell
streamlit run ui_streamlit.py
```

## Optional environment variables

- `RAG_DATA_DIR` (default: `data`)
- `RAG_CHUNKS_DIR` (default: `chunks`)
- `RAG_VECTORDB_DIR` (default: `vectordb`)
- `RAG_EMBED_MODEL` (default: `nomic-embed-text:latest`)
- `RAG_LLM_MODEL` (default: `llama3.2:latest`)
- `RAG_TOP_K` (default: `4`)
- `RAG_TEMPERATURE` (default: `0.0`)
