from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


PROMPT_TEMPLATE = """You are a climate-science assistant.
Use only the context below to answer.
If the answer is not in the context, say exactly: I don't know.

Context:
{context}

Question:
{question}

Answer in clear, concise French."""


def _deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for source in sources:
        key = (source.get("source"), source.get("page"), source.get("chunk_index"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(source)
    return unique


class RAGEngine:
    def __init__(
        self,
        vectordb_dir: Path,
        embedding_model: str,
        llm_model: str,
        top_k: int = 4,
        temperature: float = 0.0,
    ) -> None:
        if not vectordb_dir.exists() or not any(vectordb_dir.iterdir()):
            raise FileNotFoundError(
                f"Vector DB not found in {vectordb_dir}. Run embeddings.py first."
            )

        self._embeddings = OllamaEmbeddings(model=embedding_model)
        self._vector_db = Chroma(
            persist_directory=str(vectordb_dir), embedding_function=self._embeddings
        )
        self._retriever = self._vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        self._llm = ChatOllama(model=llm_model, temperature=temperature)

    def ask(self, question: str) -> dict[str, Any]:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question must not be empty.")

        docs = self._retriever.invoke(clean_question)
        context_parts: list[str] = []
        sources: list[dict[str, Any]] = []

        for index, doc in enumerate(docs, start=1):
            source = str(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page")
            chunk_index = doc.metadata.get("chunk_index")
            header = f"[Source {index}: {source}"
            if page is not None:
                header += f", page {page}"
            if chunk_index is not None:
                header += f", chunk {chunk_index}"
            header += "]"

            context_parts.append(f"{header}\n{doc.page_content}")
            sources.append({"source": source, "page": page, "chunk_index": chunk_index})

        context = "\n\n".join(context_parts) if context_parts else "No relevant context found."
        prompt = PROMPT_TEMPLATE.format(context=context, question=clean_question)
        response = self._llm.invoke(prompt)
        answer = response.content if isinstance(response.content, str) else str(response.content)

        return {"answer": answer.strip(), "sources": _deduplicate_sources(sources)}
