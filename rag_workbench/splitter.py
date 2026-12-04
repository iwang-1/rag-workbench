"""Recursive character splitting with overlap (the idea behind LangChain's RecursiveCharacterTextSplitter)."""
from __future__ import annotations

SEPARATORS = ("\n\n", "\n", ". ", " ")


def recursive_split(text: str, chunk_size: int = 500, overlap: int = 50, separators=SEPARATORS) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` characters.

    Text is cut at the coarsest separator that works (paragraph, line, sentence, word) and pieces are packed
    greedily; each chunk after the first starts with the last ``overlap`` characters of the previous one,
    trimmed to a word boundary. A single word longer than ``chunk_size`` is hard-cut.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
    pieces = _pieces(text.strip(), chunk_size, separators)
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + len(piece) > chunk_size:
            chunks.append(cur.strip())
            cur = _tail(cur, overlap) if overlap else ""
            if len(cur) + len(piece) > chunk_size:
                cur = ""
        cur += piece
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _tail(text: str, overlap: int) -> str:
    """Last ``overlap`` characters of ``text``, starting at a word boundary."""
    tail = text[-overlap:]
    if len(text) > overlap and not text[-overlap - 1].isspace():
        tail = tail.partition(" ")[2]
    return tail


def _pieces(text: str, size: int, seps) -> list[str]:
    """Break text into pieces no longer than ``size``, keeping each separator attached to its piece."""
    if len(text) <= size:
        return [text] if text else []
    for i, sep in enumerate(seps):
        if sep in text:
            out: list[str] = []
            parts = text.split(sep)
            for j, part in enumerate(parts):
                part = part + (sep if j < len(parts) - 1 else "")
                out.extend(_pieces(part, size, seps[i + 1:]) if len(part) > size else [part])
            return out
    return [text[i:i + size] for i in range(0, len(text), size)]
