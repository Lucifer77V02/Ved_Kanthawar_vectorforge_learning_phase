"""Stage 1 of CampusHelp AI: load, chunk, and index the campus handbook.

This module deliberately builds both a dense (ChromaDB) index and a sparse
(BM25) index from the exact same chunks. Stage 2 will add the search methods.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "campus_handbook.txt"
STORAGE_DIR = PROJECT_ROOT / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
CHUNKS_FILE = STORAGE_DIR / "indexed_chunks.json"
COLLECTION_NAME = "campus_handbook"

# The model specified in the project brief. It creates compact sentence vectors.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def load_handbook(source_path: Path) -> str:
    """Read a TXT or text-based PDF handbook and return its extracted text."""
    source_path = source_path.expanduser().resolve()

    if not source_path.exists():
        raise FileNotFoundError(
            f"Handbook not found: {source_path}\n"
            "Add your college's official handbook at data/campus_handbook.txt "
            "or pass its path with --source."
        )

    suffix = source_path.suffix.lower()

    if suffix in {".txt", ".md"}:
        text = source_path.read_text(encoding="utf-8-sig")
    elif suffix == ".pdf":
        reader = PdfReader(str(source_path))
        page_texts: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                # Page labels are useful when we inspect a chunk later.
                page_texts.append(f"\n[Page {page_number}]\n{extracted}")
        text = "\n\n".join(page_texts)
    else:
        raise ValueError(
            f"Unsupported handbook format: {suffix}. Use a .txt or .pdf file."
        )

    # Remove null bytes and normalize line endings without flattening paragraphs.
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip()

    if not text:
        raise ValueError(
            "No text could be extracted from the handbook. "
            "For PDFs, use a text-based PDF or convert it to TXT first; "
            "this starter stage does not perform OCR on scanned pages."
        )

    return text


def split_into_chunks(
    handbook_text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split handbook text into overlapping chunks with stable chunk IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        # Prefer paragraph and sentence boundaries before splitting by characters.
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    split_documents = splitter.create_documents([handbook_text])
    chunks: list[dict[str, Any]] = []

    for index, document in enumerate(split_documents):
        content = document.page_content.strip()
        if not content:
            continue

        chunk: dict[str, Any] = {
            "id": f"chunk_{index:04d}",
            "text": content,
            "metadata": {
                "chunk_index": index,
                "start_index": document.metadata.get("start_index"),
            },
        }
        chunks.append(chunk)

    if not chunks:
        raise ValueError("The handbook was loaded, but the splitter created no chunks.")

    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    """A small, case-insensitive tokenizer for the BM25 keyword index."""
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower())


class CampusHelpIndexer:
    """Build the Stage 1 BM25 and ChromaDB indexes for one handbook."""

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        chroma_dir: Path = CHROMA_DIR,
        chunks_file: Path = CHUNKS_FILE,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.chroma_dir = Path(chroma_dir)
        self.chunks_file = Path(chunks_file)

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_file.parent.mkdir(parents=True, exist_ok=True)

        # PersistentClient writes the vector collection to disk, so it survives
        # after this Python process exits.
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        # Load the model once and reuse it for all chunk embeddings.
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        self.bm25: BM25Okapi | None = None
        self.chunks: list[dict[str, Any]] = []

    def build(self, source_path: Path, chunk_size: int, chunk_overlap: int) -> int:
        """Load, split, embed, and index the handbook. Returns chunk count."""
        source_path = Path(source_path).expanduser().resolve()
        handbook_text = load_handbook(source_path)
        self.chunks = split_into_chunks(
            handbook_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        chunk_ids = [chunk["id"] for chunk in self.chunks]
        chunk_texts = [chunk["text"] for chunk in self.chunks]

        # Dense index: map every chunk into a vector of numbers.
        embeddings = self.embedding_model.encode(
            chunk_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        # Clear the old collection first so rerunning Stage 1 does not leave
        # duplicate or stale chunks behind.
        existing = self.collection.get()
        existing_ids = existing.get("ids", [])
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        metadatas = [
            {
                **chunk["metadata"],
                "source": source_path.name,
            }
            for chunk in self.chunks
        ]

        self.collection.add(
            ids=chunk_ids,
            documents=chunk_texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

        # Sparse index: BM25 ranks the same text chunks using word overlap.
        tokenized_chunks = [tokenize_for_bm25(text) for text in chunk_texts]
        self.bm25 = BM25Okapi(tokenized_chunks)

        # Keep a portable copy of chunk text and metadata. BM25 itself is cheap
        # to rebuild from this file in Stage 2, so we avoid fragile pickling.
        saved_data = {
            "source": str(source_path),
            "embedding_model": self.embedding_model_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunks": self.chunks,
        }
        self.chunks_file.write_text(
            json.dumps(saved_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return len(self.chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and index the CampusHelp AI handbook (Stage 1)."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Path to campus_handbook.txt or a text-based PDF.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum chunk length in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Shared characters between neighboring chunks (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=3,
        help="Number of sample chunks to print after indexing (default: 3).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.show_samples < 0:
        raise ValueError("--show-samples cannot be negative.")

    indexer = CampusHelpIndexer()
    total_chunks = indexer.build(
        source_path=args.source,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print("\nStage 1 indexing complete.")
    print(f"Source handbook : {args.source.resolve()}")
    print(f"Total chunks    : {total_chunks}")
    print(f"ChromaDB count  : {indexer.collection.count()}")
    print(f"BM25 documents  : {len(indexer.chunks)}")
    print(f"Chunk metadata  : {indexer.chunks_file}")
    print(f"Vector database : {indexer.chroma_dir}")

    if args.show_samples:
        print("\nSample chunks")
        print("=" * 80)
        for chunk in indexer.chunks[: args.show_samples]:
            print(f"\n{chunk['id']} | start_index={chunk['metadata']['start_index']}")
            print(chunk["text"])
            print("-" * 80)


if __name__ == "__main__":
    main()
