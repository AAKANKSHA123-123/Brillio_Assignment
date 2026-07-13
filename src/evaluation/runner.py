from __future__ import annotations

import random
from pathlib import Path

import yaml

from ..models import Meeting
from ..repository import MeetingRepository
from ..search import SearchService
from ..summarizer import SummarizerService
from .metrics import mrr_at_k, recall_at_k, rouge_l, topic_f1


def holdout_split(meetings: list[Meeting], holdout_ratio: float = 0.2, seed: int = 42) -> tuple[list[Meeting], list[Meeting]]:
    ids = sorted(m.meeting_id for m in meetings)
    rng = random.Random(seed)
    rng.shuffle(ids)
    split_at = int(len(ids) * (1 - holdout_ratio))
    train_ids = set(ids[:split_at])
    train = [m for m in meetings if m.meeting_id in train_ids]
    test = [m for m in meetings if m.meeting_id not in train_ids]
    return train, test


def evaluate_summarization(repo: MeetingRepository, holdout_ratio: float = 0.2) -> dict[str, object]:
    meetings = repo.meetings
    _, test = holdout_split(meetings, holdout_ratio=holdout_ratio)
    summarizer = SummarizerService(repo)

    rouge_scores: list[float] = []
    topic_f1_scores: list[float] = []
    sentiment_matches = 0

    for meeting in test:
        generated = summarizer.summarize(meeting.meeting_id, use_llm=False)
        if not generated:
            continue
        rouge_scores.append(rouge_l(generated.summary, meeting.summary.summary))
        topic_f1_scores.append(topic_f1(generated.topics, meeting.summary.topics)["f1"])
        if generated.overallSentiment == meeting.summary.overallSentiment:
            sentiment_matches += 1

    n = max(len(rouge_scores), 1)
    return {
        "task": "summarization",
        "evaluated_meetings": len(test),
        "rouge_l_mean": round(sum(rouge_scores) / n, 4),
        "topic_f1_mean": round(sum(topic_f1_scores) / n, 4),
        "sentiment_accuracy": round(sentiment_matches / n, 4),
        "mode": "rule_based",
    }


def evaluate_retrieval(
    repo: MeetingRepository,
    queries_path: Path,
    sparse_only: bool = False,
    hybrid_service=None,
) -> dict[str, object]:
    with open(queries_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or []

    sparse = SearchService(repo)
    recalls: list[float] = []
    mrrs: list[float] = []
    hybrid_recalls: list[float] = []
    hybrid_mrrs: list[float] = []

    for item in data:
        query = item["query"]
        expected = item.get("expected_meeting_ids", [])

        sparse_ids = [r.meeting_id for r in sparse.search(query, limit=10)]
        recalls.append(recall_at_k(sparse_ids, expected, k=5))
        mrrs.append(mrr_at_k(sparse_ids, expected, k=10))

        if hybrid_service and not sparse_only:
            hybrid_ids = [r.meeting_id for r in hybrid_service.search(query, limit=10)]
            hybrid_recalls.append(recall_at_k(hybrid_ids, expected, k=5))
            hybrid_mrrs.append(mrr_at_k(hybrid_ids, expected, k=10))

    result: dict[str, object] = {
        "task": "retrieval",
        "query_count": len(data),
        "sparse_recall_at_5": round(sum(recalls) / max(len(recalls), 1), 4),
        "sparse_mrr_at_10": round(sum(mrrs) / max(len(mrrs), 1), 4),
    }
    if hybrid_recalls:
        result["hybrid_recall_at_5"] = round(sum(hybrid_recalls) / len(hybrid_recalls), 4)
        result["hybrid_mrr_at_10"] = round(sum(hybrid_mrrs) / len(hybrid_mrrs), 4)
    return result


def run_full_evaluation(
    repo: MeetingRepository,
    queries_path: Path,
    hybrid_service=None,
) -> dict[str, object]:
    return {
        "summarization": evaluate_summarization(repo),
        "retrieval": evaluate_retrieval(repo, queries_path, hybrid_service=hybrid_service),
    }
