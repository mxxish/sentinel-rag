"""Document loading and recursive semantic-aware text chunking."""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".html", ".htm"}

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Document:
    """Raw document ingested from disk or API."""

    doc_id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Indexed text chunk with lineage back to its parent document."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "index": self.index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            source=str(data["source"]),
            text=str(data["text"]),
            index=int(data["index"]),
            start_char=int(data.get("start_char", 0)),
            end_char=int(data.get("end_char", len(data["text"]))),
            metadata=dict(data.get("metadata", {})),
        )


def strip_html(raw: str) -> str:
    """Convert HTML into clean readable plain text."""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = re.sub(r"</?(p|div|br|li|h[1-6]|tr)[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def make_doc_id(source: str, text: str) -> str:
    """Deterministic short SHA-256 identifier."""
    digest = hashlib.sha256(f"{source}:{text}".encode("utf-8")).hexdigest()
    return digest[:16]


def parse_document_bytes(filename: str, raw_bytes: bytes) -> Document:
    """Parse uploaded document bytes safely."""
    safe_name = Path(filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    decoded = raw_bytes.decode("utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        content = strip_html(decoded)
    elif suffix == ".json":
        parsed = json.loads(decoded)
        content = json.dumps(parsed, indent=2, ensure_ascii=False)
    else:
        content = normalize_text(decoded)

    if not content:
        raise ValueError(f"Document '{safe_name}' is empty after parsing.")

    return Document(
        doc_id=make_doc_id(safe_name, content),
        source=safe_name,
        text=content,
        metadata={"extension": suffix, "char_count": len(content)},
    )


def load_file(path: Path, base_dir: Path | None = None) -> Document:
    """Load a supported document from disk with optional path-traversal guard."""
    resolved = path.resolve()
    if base_dir is not None:
        base_resolved = base_dir.resolve()
        if not resolved.is_relative_to(base_resolved):
            raise ValueError(f"Path '{path}' escapes base directory '{base_dir}'.")
    if not resolved.is_file():
        raise FileNotFoundError(f"Document not found: {resolved}")
    source = str(resolved.relative_to(base_dir.resolve())).replace("\\", "/") if base_dir else resolved.name
    doc = parse_document_bytes(resolved.name, resolved.read_bytes())
    return Document(doc_id=make_doc_id(source, doc.text), source=source, text=doc.text, metadata=doc.metadata)


def load_directory(directory: Path) -> list[Document]:
    """Recursively load all supported documents in a directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_file(path, base_dir=directory))
    return docs


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: tuple[str, ...] = ("\n## ", "\n### ", "\n\n", "\n", ". ", " "),
) -> list[str]:
    """Split text along natural boundaries (headings, paragraphs, sentences, words)."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    for sep_idx, sep in enumerate(separators):
        if sep in text:
            parts = text.split(sep)
            remaining = separators[sep_idx + 1 :]
            merged: list[str] = []
            current = ""
            for i, part in enumerate(parts):
                piece = part if i == 0 else sep + part
                if not piece.strip():
                    continue
                if len(current) + len(piece) <= chunk_size:
                    current += piece
                else:
                    if current.strip():
                        merged.append(current.strip())
                    if len(piece) > chunk_size and remaining:
                        merged.extend(_split_recursive(piece, chunk_size, remaining))
                        current = ""
                    elif len(piece) > chunk_size:
                        merged.extend(
                            piece[j : j + chunk_size].strip()
                            for j in range(0, len(piece), chunk_size)
                            if piece[j : j + chunk_size].strip()
                        )
                        current = ""
                    else:
                        current = piece
            if current.strip():
                merged.append(current.strip())
            if merged:
                return merged

    # Fallback hard split for unbroken long tokens
    return [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]


def chunk_text(
    document: Document,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Split a Document into overlapping Chunks preserving approximate character spans."""
    if chunk_size < 50:
        raise ValueError("chunk_size must be >= 50.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    normalized = normalize_text(document.text)
    if not normalized:
        return []

    raw_pieces = _split_recursive(normalized, chunk_size)
    chunks: list[Chunk] = []
    cursor = 0

    for idx, piece in enumerate(raw_pieces):
        if idx > 0 and chunk_overlap > 0:
            prev_tail = raw_pieces[idx - 1][-chunk_overlap:]
            # Snap overlap start forward to a word boundary when possible
            space_pos = prev_tail.find(" ")
            if space_pos != -1 and space_pos < len(prev_tail) - 10:
                prev_tail = prev_tail[space_pos + 1 :]
            text = f"{prev_tail.strip()} {piece.strip()}".strip()
            if len(text) > chunk_size + chunk_overlap:
                text = piece.strip()
        else:
            text = piece.strip()

        found_at = normalized.find(piece[:40], max(0, cursor - chunk_overlap))
        start_char = found_at if found_at != -1 else cursor
        end_char = min(len(normalized), start_char + len(piece))
        cursor = end_char

        chunk_id = f"{document.doc_id}:{idx:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                source=document.source,
                text=text,
                index=idx,
                start_char=start_char,
                end_char=end_char,
                metadata={**document.metadata, "chunk_index": idx},
            )
        )
    return chunks
