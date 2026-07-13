from __future__ import annotations

import os
import time
from dataclasses import dataclass

from ..auth.models import User
from ..repository import MeetingRepository
from .hybrid import HybridRetrievalService
from .vector_store import ChunkHit


@dataclass
class Citation:
    meeting_id: str
    meeting_title: str
    time: float
    speaker: str
    snippet: str
    score: float


@dataclass
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    retrieval_strategy: str
    latency_ms: float
    model: str


class RAGService:
    def __init__(self, repository: MeetingRepository, hybrid: HybridRetrievalService) -> None:
        self._repo = repository
        self._hybrid = hybrid

    def _build_context(self, hits: list, chunk_hits: list[ChunkHit]) -> tuple[str, list[Citation]]:
        citations: list[Citation] = []
        context_parts: list[str] = []

        seen: set[str] = set()
        for result in hits:
            mid = result.meeting_id
            meeting = self._repo.get(mid)
            if not meeting or mid in seen:
                continue
            seen.add(mid)
            title = meeting.info.title
            summary = meeting.summary.summary[:400]
            context_parts.append(f"Meeting: {title}\nSummary: {summary}")
            citations.append(
                Citation(
                    meeting_id=mid,
                    meeting_title=title,
                    time=0,
                    speaker="summary",
                    snippet=summary[:200],
                    score=result.final_score,
                )
            )

        for ch in chunk_hits[:8]:
            meeting = self._repo.get(ch.meeting_id)
            title = meeting.info.title if meeting else ch.meeting_id
            context_parts.append(
                f"[{ch.time:.0f}s] {ch.speaker} ({title}): {ch.text}"
            )
            citations.append(
                Citation(
                    meeting_id=ch.meeting_id,
                    meeting_title=title,
                    time=ch.time,
                    speaker=ch.speaker,
                    snippet=ch.text[:200],
                    score=ch.score,
                )
            )

        return "\n\n".join(context_parts), citations

    def _rule_based_answer(self, question: str, citations: list[Citation]) -> str:
        if not citations:
            return "No relevant meeting evidence found for this question."
        top = citations[:3]
        parts = [f"Based on {len(citations)} retrieved sources:"]
        for c in top:
            parts.append(f"- {c.meeting_title}: {c.snippet}")
        parts.append(f"\nQuery: {question}")
        return "\n".join(parts)

    def _llm_answer(self, question: str, context: str, api_key: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package required for LLM RAG") from exc

        client = OpenAI(api_key=api_key)
        prompt = f"""You are a meeting intelligence assistant for Aegis Cloud Security.
Answer the question using ONLY the provided meeting context. Cite meeting titles when relevant.
If evidence is insufficient, say so clearly.

Context:
{context}

Question: {question}

Answer in 3-5 sentences."""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

    def query(
        self,
        question: str,
        user: User | None = None,
        use_llm: bool = False,
        limit: int = 5,
    ) -> RAGResponse:
        start = time.time()
        hits = self._hybrid.search(question, limit=limit, user=user)
        all_chunks: list[ChunkHit] = []
        for h in hits:
            all_chunks.extend(h.chunk_hits)

        context, citations = self._build_context(hits, all_chunks)
        api_key = os.getenv("OPENAI_API_KEY", "")

        if use_llm and api_key:
            answer = self._llm_answer(question, context, api_key)
            model = "gpt-4o-mini"
        else:
            answer = self._rule_based_answer(question, citations)
            model = "rule-based"

        latency = (time.time() - start) * 1000
        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations[:8],
            retrieval_strategy="hybrid_bm25_tfidf_chunks",
            latency_ms=round(latency, 1),
            model=model,
        )
