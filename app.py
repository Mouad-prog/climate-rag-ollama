from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import load_settings
from rag_engine import RAGEngine


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, description="User question for the RAG pipeline.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]


settings = load_settings()
app = FastAPI(title="IPCC RAG API", version="1.0.0")
engine: RAGEngine | None = None


@app.on_event("startup")
def startup_event() -> None:
    global engine
    engine = RAGEngine(
        vectordb_dir=settings.vectordb_dir,
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        top_k=settings.top_k,
        temperature=settings.temperature,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if engine is not None else "not_ready",
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
        "vectordb_dir": str(settings.vectordb_dir),
    }


@app.post("/ask", response_model=QueryResponse)
def ask(query: QueryRequest) -> QueryResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    try:
        result = engine.ask(query.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return QueryResponse(answer=result["answer"], sources=result["sources"])
