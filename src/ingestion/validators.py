from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_FILES = (
    "meeting-info.json",
    "transcript.json",
    "summary.json",
    "speakers.json",
    "speaker-meta.json",
    "events.json",
)


@dataclass
class ValidationError:
    meeting_id: str
    field: str
    message: str


@dataclass
class ValidationResult:
    meeting_id: str
    valid: bool
    errors: list[ValidationError] = field(default_factory=list)


def validate_meeting_dir(meeting_dir: Path) -> ValidationResult:
    meeting_id = meeting_dir.name
    errors: list[ValidationError] = []

    for filename in REQUIRED_FILES:
        if not (meeting_dir / filename).exists():
            errors.append(ValidationError(meeting_id, filename, "Missing required file"))

    if errors:
        return ValidationResult(meeting_id=meeting_id, valid=False, errors=errors)

    import json

    def read(name: str) -> object:
        with open(meeting_dir / name, encoding="utf-8") as f:
            return json.load(f)

    info = read("meeting-info.json")
    transcript = read("transcript.json")
    summary = read("summary.json")
    speaker_meta = read("speaker-meta.json")

    info_id = info.get("meetingId") if isinstance(info, dict) else None
    summary_id = summary.get("meetingId") if isinstance(summary, dict) else None

    if info_id and info_id != meeting_id:
        errors.append(ValidationError(meeting_id, "meetingId", f"meeting-info mismatch: {info_id}"))
    if summary_id and summary_id != meeting_id:
        errors.append(ValidationError(meeting_id, "meetingId", f"summary mismatch: {summary_id}"))

    duration = info.get("duration", 0) if isinstance(info, dict) else 0
    if isinstance(summary, dict):
        for km in summary.get("keyMoments", []):
            t = km.get("time", 0)
            if duration and t > duration * 60 + 120:
                errors.append(
                    ValidationError(
                        meeting_id,
                        "keyMoments.time",
                        f"Key moment time {t}s exceeds meeting duration",
                    )
                )

    meta_ids = {int(k) for k in speaker_meta.keys()} if isinstance(speaker_meta, dict) else set()
    if isinstance(transcript, dict):
        for u in transcript.get("data", []):
            sid = u.get("speaker_id")
            if sid is not None and meta_ids and sid not in meta_ids:
                errors.append(
                    ValidationError(
                        meeting_id,
                        "speaker_id",
                        f"Unknown speaker_id {sid} in transcript",
                    )
                )
                break

    return ValidationResult(meeting_id=meeting_id, valid=len(errors) == 0, errors=errors)
