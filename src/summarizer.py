from __future__ import annotations

import json
import os
from typing import Any

from .loader import format_transcript_dialogue
from .models import KeyMoment, Meeting, MeetingSummary
from .repository import MeetingRepository

SUMMARY_PROMPT = """You are a meeting intelligence assistant for Aegis Cloud Security.

Given this meeting transcript, produce JSON with exactly these fields:
- summary: string (2-4 sentences)
- actionItems: array of strings formatted as "Owner: Task"
- topics: array of lowercase topic tags
- overallSentiment: one of very-positive, positive, mixed-positive, mixed-negative, negative, very-negative
- sentimentScore: float from 1.0 to 5.0
- keyMoments: array of objects with time (seconds), text, type, speaker
  type must be one of: churn_signal, technical_issue, concern, positive_pivot, feature_gap, action_item, praise, pricing_offer

Transcript:
{transcript}

Respond with valid JSON only, no markdown."""


def _rule_based_summary(meeting: Meeting) -> MeetingSummary:
    """Fallback summarizer when no LLM API key is configured."""
    negative = sum(1 for u in meeting.utterances if u.sentimentType == "negative")
    positive = sum(1 for u in meeting.utterances if u.sentimentType == "positive")
    total = max(len(meeting.utterances), 1)

    if negative / total > 0.25:
        sentiment = "mixed-negative"
        score = 2.5
    elif positive / total > 0.2:
        sentiment = "mixed-positive"
        score = 3.5
    else:
        sentiment = "mixed-positive"
        score = 3.2

    speakers = list({u.speaker_name for u in meeting.utterances})
    summary_text = (
        f"Meeting '{meeting.info.title}' included {len(meeting.utterances)} utterances "
        f"among {len(speakers)} speakers over {meeting.info.duration:.0f} minutes."
    )

    action_items = list(meeting.summary.actionItems)
    topics = list(meeting.summary.topics) or ["general discussion"]
    key_moments = list(meeting.summary.keyMoments)

    return MeetingSummary(
        summary=summary_text,
        actionItems=action_items,
        topics=topics,
        overallSentiment=sentiment,
        sentimentScore=score,
        keyMoments=key_moments,
        meetingId=meeting.meeting_id,
    )


def _openai_summary(meeting: Meeting, api_key: str, model: str = "gpt-4o-mini") -> MeetingSummary:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package required for LLM summarization") from exc

    client = OpenAI(api_key=api_key)
    transcript = format_transcript_dialogue(meeting)
    prompt = SUMMARY_PROMPT.format(transcript=transcript)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    data: dict[str, Any] = json.loads(raw)

    key_moments = [KeyMoment(**km) for km in data.get("keyMoments", [])]
    return MeetingSummary(
        summary=data.get("summary", ""),
        actionItems=data.get("actionItems", []),
        topics=data.get("topics", []),
        overallSentiment=data.get("overallSentiment", "unknown"),
        sentimentScore=float(data.get("sentimentScore", 0)),
        keyMoments=key_moments,
        meetingId=meeting.meeting_id,
    )


class SummarizerService:
    def __init__(self, repository: MeetingRepository) -> None:
        self._repo = repository

    def summarize(self, meeting_id: str, use_llm: bool = False) -> MeetingSummary | None:
        meeting = self._repo.get(meeting_id)
        if not meeting:
            return None

        api_key = os.getenv("OPENAI_API_KEY", "")
        if use_llm and api_key:
            return _openai_summary(meeting, api_key)
        return _rule_based_summary(meeting)
