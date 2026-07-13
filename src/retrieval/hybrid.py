from __future__ import annotations

from dataclasses import dataclass

from ..auth.models import User
from ..auth.rbac import can_access_customer
from ..models import Meeting, SearchResult
from ..repository import MeetingRepository
from ..search import SearchService
from .vector_store import ChunkHit, ChunkVectorStore


@dataclass
class HybridSearchResult:
    meeting_id: str
    title: str
    final_score: float
    sparse_score: float
    dense_score: float
    snippet: str
    match_field: str
    chunk_hits: list[ChunkHit]


class HybridRetrievalService:
    SPARSE_WEIGHT = 0.4
    DENSE_WEIGHT = 0.6

    def __init__(self, repository: MeetingRepository, vector_store: ChunkVectorStore) -> None:
        self._repo = repository
        self._sparse = SearchService(repository)
        self._vector_store = vector_store

    def _allowed_meeting_ids(self, user: User | None) -> set[str] | None:
        if not user or user.role == "admin" or not user.customer_scope:
            return None
        allowed = set()
        for m in self._repo.meetings:
            if can_access_customer(user.role, user.customer_scope, m.customer_name):
                allowed.add(m.meeting_id)
        return allowed

    def _meeting_title(self, meeting_id: str) -> str:
        m = self._repo.get(meeting_id)
        return m.info.title if m else meeting_id

    def search(
        self,
        query: str,
        limit: int = 10,
        user: User | None = None,
    ) -> list[HybridSearchResult]:
        allowed = self._allowed_meeting_ids(user)

        sparse_results = self._sparse.search(query, limit=limit * 3)
        if allowed is not None:
            sparse_results = [r for r in sparse_results if r.meeting_id in allowed]

        dense_hits = self._vector_store.search(query, limit=limit * 3, meeting_ids=allowed)

        sparse_by_id: dict[str, SearchResult] = {r.meeting_id: r for r in sparse_results}
        dense_by_id: dict[str, list[ChunkHit]] = {}
        for hit in dense_hits:
            dense_by_id.setdefault(hit.meeting_id, []).append(hit)

        all_ids = set(sparse_by_id) | set(dense_by_id)
        if not all_ids:
            return []

        max_sparse = max((r.score for r in sparse_results), default=1.0) or 1.0
        max_dense = max((h.score for h in dense_hits), default=1.0) or 1.0

        fused: list[HybridSearchResult] = []
        for mid in all_ids:
            sparse = sparse_by_id.get(mid)
            dense_list = dense_by_id.get(mid, [])
            sparse_score = (sparse.score / max_sparse) if sparse else 0.0
            dense_score = (max(h.score for h in dense_list) / max_dense) if dense_list else 0.0
            final = self.SPARSE_WEIGHT * sparse_score + self.DENSE_WEIGHT * dense_score

            if sparse:
                snippet = sparse.snippet
                match_field = sparse.match_field
                title = sparse.title
            elif dense_list:
                best = dense_list[0]
                snippet = best.text[:220]
                match_field = "transcript_chunk"
                title = self._meeting_title(mid)
            else:
                continue

            fused.append(
                HybridSearchResult(
                    meeting_id=mid,
                    title=title,
                    final_score=round(final, 4),
                    sparse_score=round(sparse_score, 4),
                    dense_score=round(dense_score, 4),
                    snippet=snippet,
                    match_field=match_field,
                    chunk_hits=dense_list[:3],
                )
            )

        fused.sort(key=lambda r: r.final_score, reverse=True)
        return fused[:limit]

    def debug_scores(self, query: str, limit: int = 10, user: User | None = None) -> list[dict[str, object]]:
        return [
            {
                "meeting_id": r.meeting_id,
                "title": r.title,
                "final_score": r.final_score,
                "sparse_score": r.sparse_score,
                "dense_score": r.dense_score,
                "match_field": r.match_field,
                "snippet": r.snippet,
            }
            for r in self.search(query, limit=limit, user=user)
        ]
