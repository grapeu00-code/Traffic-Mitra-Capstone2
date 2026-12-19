"""Load and chunk local PDF and Markdown documents."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
import pymupdf as fitz

@dataclass(frozen=True)
class KnowledgeDocument:
    text: str
    source: str
    page: int | None = None

@dataclass(frozen=True)
class TextChunk:
    text: str
    source: str
    page: int | None = None

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def load_documents(data_dir: str | Path) -> list[KnowledgeDocument]:
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge directory does not exist: {directory}")
    documents = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".md"}:
            continue
        if path.suffix.lower() == ".md":
            text = clean_text(path.read_text(encoding="utf-8"))
            if text:
                documents.append(KnowledgeDocument(text, path.name))
        else:
            try:
                with fitz.open(path) as pdf:
                    if pdf.is_encrypted:
                        raise ValueError("PDF is encrypted")
                    for number, page in enumerate(pdf, start=1):
                        text = clean_text(page.get_text("text"))
                        if text:
                            documents.append(KnowledgeDocument(text, path.name, number))
            except Exception as exc:
                raise ValueError(f"Could not read PDF '{path.name}': {exc}") from exc
    if not documents:
        raise ValueError(f"No readable PDF or Markdown text found in {directory}")
    return documents

def chunk_documents(documents: list[KnowledgeDocument], chunk_size: int = 900,
                    overlap: int = 150) -> list[TextChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks = []
    step = chunk_size - overlap
    for document in documents:
        text = clean_text(document.text)
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(text.rfind("\n", start, end),
                               text.rfind(". ", start, end),
                               text.rfind(" ", start, end))
                if boundary > start + chunk_size // 2:
                    end = boundary + (1 if text[boundary] == "\n" else 0)
            piece = text[start:end].strip()
            if piece:
                chunks.append(TextChunk(piece, document.source, document.page))
            if end >= len(text):
                break
            start = max(start + 1, end - overlap if end > start + overlap else start + step)
    return chunks
