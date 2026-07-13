from __future__ import annotations

import math
import re
from collections import Counter

from .loader import format_transcript_dialogue
from .models import Meeting, SearchResult
from .repository import MeetingRepository

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class SearchService:
    def __init__(self, repository: MeetingRepository) -> None:
        self._repo = repository
        self._index: list[dict[str, object]] = []
        self._idf: dict[str, float] = {}
        self._built = False

    def _build_index(self) -> None:
        if self._built:
            return

        doc_freq: Counter[str] = Counter()
        entries: list[dict[str, object]] = []

        for meeting in self._repo.meetings:
            fields = {
                "title": meeting.info.title,
                "summary": meeting.summary.summary,
                "topics": " ".join(meeting.summary.topics),
                "transcript": " ".join(u.sentence for u in meeting.utterances),
            }
            tokens_per_field = {k: tokenize(v) for k, v in fields.items()}
            all_tokens = set()
            for toks in tokens_per_field.values():
                all_tokens.update(toks)
            for tok in all_tokens:
                doc_freq[tok] += 1

            entries.append(
                {
                    "meeting": meeting,
                    "fields": fields,
                    "tokens_per_field": tokens_per_field,
                }
            )

        n_docs = len(entries)
        self._idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1 for term, freq in doc_freq.items()
        }
        self._index = entries
        self._built = True

    def _tfidf_score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        score = 0.0
        for qt in query_tokens:
            if qt in tf:
                tf_weight = 1 + math.log(1 + tf[qt])
                idf_weight = self._idf.get(qt, 1.0)
                score += tf_weight * idf_weight / math.sqrt(doc_len)
        return score

    def _best_snippet(self, meeting: Meeting, query_tokens: list[str]) -> tuple[str, str]:
        best_score = 0.0
        best_text = meeting.summary.summary[:200]
        best_field = "summary"

        candidates = [
            ("title", meeting.info.title),
            ("summary", meeting.summary.summary),
            ("topics", ", ".join(meeting.summary.topics)),
        ]
        for u in meeting.utterances:
            candidates.append(("transcript", u.sentence))

        for field, text in candidates:
            toks = tokenize(text)
            score = self._tfidf_score(query_tokens, toks)
            if score > best_score:
                best_score = score
                best_text = text
                best_field = field

        if len(best_text) > 220:
            best_text = best_text[:217] + "..."
        return best_field, best_text

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        self._build_index()
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored: list[SearchResult] = []
        for entry in self._index:
            meeting: Meeting = entry["meeting"]  # type: ignore[assignment]
            tokens_per_field: dict[str, list[str]] = entry["tokens_per_field"]  # type: ignore[assignment]

            field_scores = {
                field: self._tfidf_score(query_tokens, toks) * weight
                for field, toks in tokens_per_field.items()
                for weight in [{"title": 2.0, "topics": 1.5, "summary": 1.2, "transcript": 1.0}[field]]
            }
            total = sum(field_scores.values())
            if total <= 0:
                continue

            best_field = max(field_scores, key=field_scores.get)  # type: ignore[arg-type]
            _, snippet = self._best_snippet(meeting, query_tokens)

            scored.append(
                SearchResult(
                    meeting_id=meeting.meeting_id,
                    title=meeting.info.title,
                    score=round(total, 4),
                    snippet=snippet,
                    match_field=best_field,
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:limit]

    def search_transcript(self, meeting_id: str, query: str) -> list[dict[str, object]]:
        meeting = self._repo.get(meeting_id)
        if not meeting:
            return []

        query_tokens = set(tokenize(query))
        hits = []
        for u in meeting.utterances:
            utokens = set(tokenize(u.sentence))
            overlap = query_tokens & utokens
            if overlap:
                hits.append(
                    {
                        "time": u.time,
                        "speaker": u.speaker_name,
                        "sentence": u.sentence,
                        "matched_tokens": sorted(overlap),
                    }
                )
        return hits
