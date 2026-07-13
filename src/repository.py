from __future__ import annotations

from pathlib import Path

from .config import AUDIT_DIR, DEFAULT_DATASET_PATH
from .ingestion.pipeline import IngestionPipeline
from .models import Meeting, MeetingListItem


class MeetingRepository:
    def __init__(self, dataset_path: Path | None = None) -> None:
        self._dataset_path = dataset_path or DEFAULT_DATASET_PATH
        self._pipeline = IngestionPipeline(self._dataset_path)
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        audit_path = AUDIT_DIR / "last_ingestion.json"
        self._pipeline.run(persist_audit=audit_path)
        self._loaded = True

    @property
    def meetings(self) -> list[Meeting]:
        self.load()
        return list(self._pipeline.meetings.values())

    def get(self, meeting_id: str) -> Meeting | None:
        self.load()
        return self._pipeline.meetings.get(meeting_id)

    def list_items(self) -> list[MeetingListItem]:
        self.load()
        items: list[MeetingListItem] = []
        for m in self._pipeline.meetings.values():
            churn_count = sum(1 for km in m.summary.keyMoments if km.type == "churn_signal")
            items.append(
                MeetingListItem(
                    meeting_id=m.meeting_id,
                    title=m.info.title,
                    meeting_type=m.meeting_type,
                    customer_name=m.customer_name,
                    product_module=m.product_module,
                    overall_sentiment=m.summary.overallSentiment,
                    sentiment_score=m.summary.sentimentScore,
                    duration=m.info.duration,
                    start_time=m.info.startTime,
                    churn_signal_count=churn_count,
                    action_item_count=len(m.summary.actionItems),
                )
            )
        return items

    @property
    def ingestion_pipeline(self) -> IngestionPipeline:
        self.load()
        return self._pipeline

    def reingest(self) -> dict[str, object]:
        self._loaded = False
        audit_path = AUDIT_DIR / "last_ingestion.json"
        run = self._pipeline.run(persist_audit=audit_path)
        self._loaded = True
        return run.to_dict()
