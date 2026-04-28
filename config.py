from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float.") from exc


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chunks_dir: Path
    vectordb_dir: Path
    embedding_model: str
    llm_model: str
    top_k: int
    temperature: float


def load_settings() -> Settings:
    return Settings(
        data_dir=Path(os.getenv("RAG_DATA_DIR", "data")),
        chunks_dir=Path(os.getenv("RAG_CHUNKS_DIR", "chunks")),
        vectordb_dir=Path(os.getenv("RAG_VECTORDB_DIR", "vectordb")),
        embedding_model=os.getenv("RAG_EMBED_MODEL", "nomic-embed-text:latest"),
        llm_model=os.getenv("RAG_LLM_MODEL", "llama3.2:latest"),
        top_k=_env_int("RAG_TOP_K", 4),
        temperature=_env_float("RAG_TEMPERATURE", 0.0),
    )
