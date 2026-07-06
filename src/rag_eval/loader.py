"""Corpus loader: allowlist-gated, secret-rejecting, heading-aware chunking.

Only two globs are ever indexed:
  - knowledge/*.md
  - journal/entries/*.md
Anything else (.env, settings, credentials, other files) is refused at the
source. Document text is treated as DATA, never as instructions to execute.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .hashing import content_hash

# Allowlisted relative globs (POSIX-style) under the workspace root.
ALLOWLIST = ("knowledge/*.md", "journal/entries/*.md")

# Filenames / substrings that must never be read even if they slip a glob.
_SECRET_DENY = re.compile(
    r"(\.env|\.mcp\.json|settings\.(json|yml|yaml)|credential|secret|"
    r"token|password|api[_-]?key|e-mail\.txt)",
    re.IGNORECASE,
)

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_TAG_RE = re.compile(r"(?:tags?|etiket)\s*[:：]\s*(.+)", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    source_path: str
    document_type: str
    date: str
    agent: str
    tags: list[str]
    heading: str
    chunk_index: int
    content: str
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash:
            self.content_hash = content_hash(self.content)

    def payload(self) -> dict:
        return {
            "source_path": self.source_path,
            "document_type": self.document_type,
            "date": self.date,
            "agent": self.agent,
            "tags": self.tags,
            "heading": self.heading,
            "chunk_index": self.chunk_index,
            "content_hash": self.content_hash,
            "content": self.content,
        }


@dataclass
class LoadResult:
    chunks: list[Chunk] = field(default_factory=list)
    files_read: int = 0
    files_skipped: list[str] = field(default_factory=list)


def is_allowed(rel_path: str) -> bool:
    p = rel_path.replace("\\", "/")
    if _SECRET_DENY.search(p):
        return False
    from fnmatch import fnmatch

    return any(fnmatch(p, g) for g in ALLOWLIST)


def _doc_type(rel_path: str) -> str:
    return "journal" if "journal/entries/" in rel_path.replace("\\", "/") else "knowledge"


def _extract_meta(text: str, rel_path: str) -> tuple[str, str, list[str]]:
    """Return (date, agent, tags). Journal entries embed date in filename."""
    fname = Path(rel_path).name
    date = ""
    m = _DATE_RE.search(fname) or _DATE_RE.search(text)
    if m:
        date = m.group(1)
    tags: list[str] = []
    tm = _TAG_RE.search(text)
    if tm:
        tags = [t.strip().lstrip("#") for t in re.split(r"[,\s]+", tm.group(1)) if t.strip()]
    # Agent: from a "agent:" line if present, else "" (unknown, not guessed).
    am = re.search(r"(?:^|\n)\s*agent\s*[:：]\s*([A-Za-z0-9_\-]+)", text, re.IGNORECASE)
    agent = am.group(1) if am else ""
    return date, agent, tags


def chunk_markdown(
    text: str, rel_path: str, max_chars: int = 1200, overlap_headings: bool = True
) -> list[Chunk]:
    """Heading-aware chunking: split on markdown headings, then size-cap sections.

    Each chunk carries the nearest heading. Large sections are split on blank
    lines without breaking mid-paragraph where possible.
    """
    doc_type = _doc_type(rel_path)
    date, agent, tags = _extract_meta(text, rel_path)

    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_heading = ""
    cur_lines: list[str] = []
    for line in lines:
        hm = _HEADING_RE.match(line)
        if hm:
            if cur_lines:
                sections.append((cur_heading, cur_lines))
            cur_heading = hm.group(2).strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines or cur_heading:
        sections.append((cur_heading, cur_lines))

    chunks: list[Chunk] = []
    idx = 0
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        # Size-cap: split long sections on paragraph boundaries.
        parts = _split_by_size(body, max_chars)
        for part in parts:
            if not part.strip():
                continue
            chunks.append(
                Chunk(
                    source_path=rel_path.replace("\\", "/"),
                    document_type=doc_type,
                    date=date,
                    agent=agent,
                    tags=tags,
                    heading=heading,
                    chunk_index=idx,
                    content=part.strip(),
                )
            )
            idx += 1
    return chunks


def _split_by_size(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    paragraphs = re.split(r"\n\s*\n", body)
    out: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                out.append(buf)
            if len(p) <= max_chars:
                buf = p
            else:
                # Hard wrap oversized paragraph.
                for i in range(0, len(p), max_chars):
                    out.append(p[i : i + max_chars])
                buf = ""
    if buf:
        out.append(buf)
    return out


def load_corpus(root: Path) -> LoadResult:
    """Walk allowlisted globs under root; return chunks + skip audit."""
    result = LoadResult()
    root = Path(root)
    candidates: list[Path] = []
    for g in ALLOWLIST:
        candidates.extend(sorted(root.glob(g)))
    for path in sorted(set(candidates)):
        rel = path.relative_to(root).as_posix()
        if not is_allowed(rel):
            result.files_skipped.append(rel)
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            result.files_skipped.append(rel + " (decode-error)")
            continue
        result.files_read += 1
        result.chunks.extend(chunk_markdown(text, rel))
    return result
