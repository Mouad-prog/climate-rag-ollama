from __future__ import annotations

import argparse
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract_documents_from_pdf(pdf_path: Path) -> list[Document]:
    reader = PdfReader(str(pdf_path))
    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={"source": pdf_path.name, "page": page_number},
            )
        )

    return documents


def split_documents(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


def save_chunks(chunks: list[Document], output_file: Path) -> None:
    payload = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks
    ]
    output_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_ingestion(
    data_dir: Path,
    chunks_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    max_files: int | None,
) -> tuple[int, int]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if max_files is not None:
        pdf_files = pdf_files[:max_files]

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    chunks_dir.mkdir(parents=True, exist_ok=True)
    processed_files = 0
    total_chunks = 0

    for pdf_file in pdf_files:
        pages = extract_documents_from_pdf(pdf_file)
        if not pages:
            print(f"Skipped {pdf_file.name}: no extractable text")
            continue

        chunks = split_documents(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        output_file = chunks_dir / f"{pdf_file.stem}.json"
        save_chunks(chunks, output_file)

        processed_files += 1
        total_chunks += len(chunks)
        print(f"Saved {len(chunks)} chunks -> {output_file}")

    return processed_files, total_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and chunk PDF files for RAG.")
    parser.add_argument("--data-dir", default="data", help="Directory that contains PDFs.")
    parser.add_argument(
        "--chunks-dir", default="chunks", help="Directory where chunk JSON files are written."
    )
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in chars.")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in chars.")
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files, chunks = run_ingestion(
        data_dir=Path(args.data_dir),
        chunks_dir=Path(args.chunks_dir),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_files=args.max_files,
    )
    print(f"Ingestion complete: {files} file(s), {chunks} chunk(s).")


if __name__ == "__main__":
    main()
