from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

MeetingType = Literal["support", "customer", "internal"]
SentimentType = Literal[
    "very-positive",
    "positive",
    "mixed-positive",
    "mixed-negative",
    "negative",
    "very-negative",
    "unknown",
]
KeyMomentType = Literal[
    "churn_signal",
    "technical_issue",
    "concern",
    "positive_pivot",
    "feature_gap",
    "action_item",
    "praise",
    "pricing_offer",
]


class Utterance(BaseModel):
    sentence: str
    speaker_name: str
    sentimentType: str = "neutral"
    speaker_id: int = 0
    time: float = 0.0
    endTime: float = 0.0
    averageConfidence: float = 0.0
    index: int = 0


class KeyMoment(BaseModel):
    time: float
    text: str
    type: str
    speaker: str


class MeetingInfo(BaseModel):
    meetingId: str
    title: str
    organizerEmail: str = ""
    host: str = ""
    startTime: str = ""
    endTime: str = ""
    duration: float = 0.0
    allEmails: list[str] = Field(default_factory=list)
    invitees: list[str] = Field(default_factory=list)


class MeetingSummary(BaseModel):
    summary: str = ""
    actionItems: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    overallSentiment: str = "unknown"
    sentimentScore: float = 0.0
    keyMoments: list[KeyMoment] = Field(default_factory=list)
    meetingId: str = ""


class SpeakerTurn(BaseModel):
    speakerName: str
    timestamp: float
    endTimeTs: float


class PlatformEvent(BaseModel):
    participantName: str
    timestamp: int = 0
    type: str
    time: float = 0.0


class Meeting(BaseModel):
    meeting_id: str
    info: MeetingInfo
    summary: MeetingSummary
    utterances: list[Utterance] = Field(default_factory=list)
    speakers: list[SpeakerTurn] = Field(default_factory=list)
    speaker_meta: dict[str, str] = Field(default_factory=dict)
    events: list[PlatformEvent] = Field(default_factory=list)
    meeting_type: MeetingType = "internal"
    customer_name: str | None = None
    product_module: str | None = None


class MeetingListItem(BaseModel):
    meeting_id: str
    title: str
    meeting_type: MeetingType
    customer_name: str | None = None
    product_module: str | None = None
    overall_sentiment: str
    sentiment_score: float
    duration: float
    start_time: str
    churn_signal_count: int = 0
    action_item_count: int = 0


class ActionItem(BaseModel):
    owner: str
    task: str
    meeting_id: str
    meeting_title: str
    customer_name: str | None = None


class SearchResult(BaseModel):
    meeting_id: str
    title: str
    score: float
    snippet: str
    match_field: str


class CustomerHealth(BaseModel):
    customer_name: str
    meeting_count: int
    health_score: float
    avg_sentiment_score: float
    churn_signal_count: int
    feature_gap_count: int
    praise_count: int
    latest_sentiment: str
    meeting_ids: list[str] = Field(default_factory=list)


class AnalyticsOverview(BaseModel):
    total_meetings: int
    meetings_by_type: dict[str, int]
    sentiment_distribution: dict[str, int]
    top_topics: list[dict[str, Any]]
    key_moment_distribution: dict[str, int]
    meetings_with_churn_signals: int
    total_action_items: int
    customers_tracked: int
    at_risk_customers: int
