"""Document loading and chunking with metadata."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    page: int | None = None
    source: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        loc = f", p.{self.page}" if self.page else ""
        return f"[{self.title} — {self.heading}{loc}]"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "document"


def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown-ish text into (title, [(heading, body), ...])."""
    title = "Untitled document"
    sections: list[tuple[str, str]] = []
    heading = "Introduction"
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("# ") and title == "Untitled document":
            title = line[2:].strip()
        elif line.startswith("## "):
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
            heading = line[3:].strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf).strip()))
    return title, [(h, b) for h, b in sections if b]


def chunk_text(text: str, doc_id: str, source: str = "",
               max_words: int = 140, overlap_words: int = 30) -> list[Chunk]:
    """Chunk by section, then by sliding word window with overlap."""
    title, sections = split_sections(text)
    chunks: list[Chunk] = []
    for heading, body in sections:
        words = body.split()
        if not words:
            continue
        step = max(1, max_words - overlap_words)
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + max_words])
            digest = hashlib.sha1(
                f"{doc_id}|{heading}|{start}|{piece[:80]}".encode()).hexdigest()[:10]
            chunks.append(Chunk(
                chunk_id=f"{doc_id}:{digest}", doc_id=doc_id, title=title,
                heading=heading, text=piece, source=source))
            if start + max_words >= len(words):
                break
    return chunks


def load_text_bytes(name: str, data: bytes) -> tuple[str, str]:
    """Return (text, engine) for TXT/MD/PDF bytes. PDF: Docling if
    installed, else pypdf fallback. Engine is always reported honestly."""
    suffix = Path(name).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return data.decode("utf-8", errors="replace"), "plain text"
    if suffix == ".pdf":
        try:
            from docling.document_converter import DocumentConverter  # type: ignore
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
                fh.write(data)
                tmp = fh.name
            try:
                result = DocumentConverter().convert(tmp)
                return result.document.export_to_markdown(), "Docling"
            finally:
                os.unlink(tmp)
        except Exception:
            pass
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return "\n\n".join(pages), "pypdf fallback (Docling unavailable or failed)"
    raise ValueError(f"Unsupported file type: {suffix or name}. Use PDF, TXT or MD.")


def file_fingerprint(name: str, data: bytes) -> str:
    """Stable identity for an uploaded file: name + size + content hash.

    Streamlit re-runs the whole script on every interaction while the file
    stays in the uploader widget, so uploads must be keyed by identity —
    otherwise the same document gets indexed again on every rerun.
    """
    digest = hashlib.sha256(data).hexdigest()
    return f"{name}:{len(data)}:{digest}"


def index_upload(store: dict[str, list[Chunk]], name: str, data: bytes,
                 chunks: list[Chunk]) -> bool:
    """Add an upload's chunks to ``store`` once per file identity.

    Returns True if the file was newly indexed, False if this exact file
    (same name, size and content) was already in the store. A file with
    the same name but different content has a different fingerprint and is
    indexed as a separate document.
    """
    key = file_fingerprint(name, data)
    if key in store:
        return False
    store[key] = chunks
    return True


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(text, doc_id=path.stem, source=path.name))
    return chunks
