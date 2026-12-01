"""Declared chunking strategy: fixed word windows with overlap."""
import re
CHUNK_WORDS = 32
OVERLAP_WORDS = 6

def chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS):
    words = re.findall(r"\S+", text or "")
    if not words:
        return []
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Invalid chunking parameters")
    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        part = words[start:start + chunk_words]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks
