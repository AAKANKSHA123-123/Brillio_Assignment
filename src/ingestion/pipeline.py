from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..loader import load_meeting
from ..models import Meeting
from .chunker import TranscriptChunk, chunk_meeting
from .validators import ValidationError, ValidationResult, validate_meeting_dir


@dataclass
class IngestionRun:
    run_id: str
    started_at: float
    completed_at: float | None = None
    total_discovered: int = 0
    total_valid: int = 0
    total_ingested: int = 0
    total_failed: int = 0
    failures: list[ValidationError] = field(default_factory=list)
    meeting_ids: list[str] = field(default_factory=list)
    chunks: list[TranscriptChunk] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        end = self.completed_at or time.time()
        return round(end - self.started_at, 3)

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "duration_seconds": self.duration_seconds,
            "total_discovered": self.total_discovered,
            "total_valid": self.total_valid,
            "total_ingested": self.total_ingested,
            "total_failed": self.total_failed,
            "meeting_ids": self.meeting_ids,
            "chunk_count": len(self.chunks),
            "failures": [{"meeting_id": f.meeting_id, "field": f.field, "message": f.message} for f in self.failures],
        }


class IngestionPipeline:
    def __init__(self, dataset_path: Path) -> None:
        self._dataset_path = dataset_path
        self._last_run: IngestionRun | None = None
        self._meetings: dict[str, Meeting] = {}
        self._chunks: list[TranscriptChunk] = []

    @property
    def last_run(self) -> IngestionRun | None:
        return self._last_run

    @property
    def meetings(self) -> dict[str, Meeting]:
        return self._meetings

    @property
    def chunks(self) -> list[TranscriptChunk]:
        return self._chunks

    def run(self, persist_audit: Path | None = None) -> IngestionRun:
        run = IngestionRun(run_id=str(uuid.uuid4())[:8], started_at=time.time())
        meetings: dict[str, Meeting] = {}
        all_chunks: list[TranscriptChunk] = []

        if not self._dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self._dataset_path}")

        dirs = sorted(p for p in self._dataset_path.iterdir() if p.is_dir())
        run.total_discovered = len(dirs)

        for meeting_dir in dirs:
            result: ValidationResult = validate_meeting_dir(meeting_dir)
            if not result.valid:
                run.total_failed += 1
                run.failures.extend(result.errors)
                continue

            run.total_valid += 1
            try:
                meeting = load_meeting(meeting_dir)
                meetings[meeting.meeting_id] = meeting
                chunks = chunk_meeting(meeting)
                all_chunks.extend(chunks)
                run.meeting_ids.append(meeting.meeting_id)
                run.total_ingested += 1
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                run.total_failed += 1
                run.failures.append(
                    ValidationError(meeting_dir.name, "parse", str(exc)),
                )

        run.chunks = all_chunks
        run.completed_at = time.time()
        self._meetings = meetings
        self._chunks = all_chunks
        self._last_run = run

        if persist_audit:
            persist_audit.parent.mkdir(parents=True, exist_ok=True)
            with open(persist_audit, "w", encoding="utf-8") as f:
                json.dump(run.to_dict(), f, indent=2)

        return run
