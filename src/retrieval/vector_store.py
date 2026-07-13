from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..ingestion.chunker import TranscriptChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class ChunkHit:
    chunk_id: str
    meeting_id: str
    score: float
    text: str
    speaker: str
    time: float
    customer_name: str | None
    meeting_type: str
    product_module: str | None


class ChunkVectorStore:
    def __init__(self) -> None:
        self._chunks: list[TranscriptChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._built = False

    def build(self, chunks: list[TranscriptChunk]) -> None:
        self._chunks = chunks
        if not chunks:
            self._built = True
            return
        texts = [c.text for c in chunks]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z0-9]+\b",
            max_features=8000,
        )
        self._matrix = self._vectorizer.fit_transform(texts)
        self._built = True

    def search(self, query: str, limit: int = 10, meeting_ids: set[str] | None = None) -> list[ChunkHit]:
        if not self._built or not self._chunks or self._vectorizer is None or self._matrix is None:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()

        hits: list[ChunkHit] = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            chunk = self._chunks[idx]
            if meeting_ids and chunk.meeting_id not in meeting_ids:
                continue
            hits.append(
                ChunkHit(
                    chunk_id=chunk.chunk_id,
                    meeting_id=chunk.meeting_id,
                    score=round(float(score), 4),
                    text=chunk.text,
                    speaker=chunk.speaker,
                    time=chunk.time,
                    customer_name=chunk.customer_name,
                    meeting_type=chunk.meeting_type,
                    product_module=chunk.product_module,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def is_ready(self) -> bool:
        return self._built and bool(self._chunks)
