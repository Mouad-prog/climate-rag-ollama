from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def load_documents_from_chunks(chunks_dir: Path) -> list[Document]:
    if not chunks_dir.exists():
        raise FileNotFoundError(f"Chunks directory not found: {chunks_dir}")

    documents: list[Document] = []
    chunk_files = sorted(chunks_dir.glob("*.json"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found in {chunks_dir}")

    for chunk_file in chunk_files:
        items = json.loads(chunk_file.read_text(encoding="utf-8"))
        for item in items:
            content = (item.get("page_content") or "").strip()
            if not content:
                continue
            metadata = item.get("metadata") or {}
            metadata.setdefault("chunk_file", chunk_file.name)
            documents.append(Document(page_content=content, metadata=metadata))

    if not documents:
        raise ValueError("Chunk files were found, but no usable text chunks were loaded.")

    return documents


def build_vector_db(
    chunks_dir: Path,
    vectordb_dir: Path,
    embedding_model: str,
    reset: bool,
) -> int:
    if reset and vectordb_dir.exists():
        shutil.rmtree(vectordb_dir)

    vectordb_dir.mkdir(parents=True, exist_ok=True)
    documents = load_documents_from_chunks(chunks_dir)
    embedder = OllamaEmbeddings(model=embedding_model)

    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embedder,
        persist_directory=str(vectordb_dir),
    )
    if hasattr(vector_db, "persist"):
        vector_db.persist()

    return len(documents)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create embeddings and persist a Chroma DB.")
    parser.add_argument(
        "--chunks-dir", default="chunks", help="Directory that contains chunk JSON files."
    )
    parser.add_argument(
        "--vectordb-dir", default="vectordb", help="Directory where Chroma DB is stored."
    )
    parser.add_argument(
        "--embedding-model",
        default="nomic-embed-text:latest",
        help="Local Ollama embedding model name.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing vector DB directory before writing new embeddings.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total = build_vector_db(
        chunks_dir=Path(args.chunks_dir),
        vectordb_dir=Path(args.vectordb_dir),
        embedding_model=args.embedding_model,
        reset=args.reset,
    )
    print(f"Embedding complete: {total} chunk(s) indexed.")


if __name__ == "__main__":
    main()
