from dataclasses import dataclass

import pymupdf

from config import CHUNK_OVERLAP, CHUNK_WORDS, MAX_FILE_MB


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def split_words(text: str) -> list[str]:
    """Split text into overlapping chunks of words."""
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def process_pdf(name: str, data: bytes) -> tuple[list[Chunk], list[str]]:
    """Return the chunks of one PDF, plus any warnings."""
    if not data:
        return [], [f"{name}: the file is empty."]
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return [], [f"{name}: larger than {MAX_FILE_MB} MB."]

    chunks: list[Chunk] = []
    warnings: list[str] = []
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                return [], [f"{name}: password-protected."]
            for number, page in enumerate(doc, start=1):
                try:
                    text = page.get_text()
                except Exception as error:
                    warnings.append(f"{name}, page {number}: {error}")
                    continue
                if not text.strip():
                    warnings.append(f"{name}, page {number}: no text found.")
                    continue
                chunks += [Chunk(t, name, number) for t in split_words(text)]
    except Exception as error:
        warnings.append(f"{name}: could not read PDF ({error}).")

    if not chunks and not warnings:
        warnings.append(f"{name}: no pages found.")
    return chunks, warnings


def process_pdfs(
    files: list[tuple[str, bytes]],
) -> tuple[list[Chunk], list[str]]:
    """Process several (filename, contents) pairs."""
    all_chunks: list[Chunk] = []
    all_warnings: list[str] = []
    for name, data in files:
        chunks, warnings = process_pdf(name, data)
        all_chunks += chunks
        all_warnings += warnings
    return all_chunks, all_warnings
