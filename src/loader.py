from __future__ import annotations

import json
import re
from pathlib import Path

from .config import DEFAULT_DATASET_PATH
from .models import (
    KeyMoment,
    Meeting,
    MeetingInfo,
    MeetingSummary,
    MeetingType,
    PlatformEvent,
    SpeakerTurn,
    Utterance,
)

MODULE_KEYWORDS: dict[str, list[str]] = {
    "Identity": ["sso", "saml", "scim", "mfa", "ldap", "identity", "provisioning", "okta"],
    "Detect": ["detect", "siem", "alert", "false positive", "threat", "monitoring"],
    "Protect": ["backup", "restore", "recovery", "protect", "rto", "rpo"],
    "Comply": ["comply", "compliance", "soc 2", "iso 27001", "pci", "audit", "report"],
    "Billing": ["billing", "invoice", "overage", "charge", "pricing"],
}


def classify_meeting(title: str) -> MeetingType:
    if title.startswith("Support Case"):
        return "support"
    if title.startswith("Aegis /"):
        return "customer"
    return "internal"


def extract_customer_name(title: str, meeting_type: MeetingType) -> str | None:
    if meeting_type == "customer":
        match = re.match(r"Aegis / (.+?) - ", title)
        return match.group(1).strip() if match else None
    if meeting_type == "support":
        match = re.match(r"Support Case #\d+ - (.+?) - ", title)
        if match:
            return match.group(1).strip()
        match = re.match(r"Support Case #\d+ - (.+)$", title)
        return match.group(1).strip() if match else None
    return None


def infer_product_module(title: str, topics: list[str]) -> str | None:
    text = f"{title} {' '.join(topics)}".lower()
    scores: dict[str, int] = {}
    for module, keywords in MODULE_KEYWORDS.items():
        scores[module] = sum(1 for kw in keywords if kw in text)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def _read_json(path: Path) -> object:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_meeting(meeting_dir: Path) -> Meeting:
    meeting_id = meeting_dir.name
    info_raw = _read_json(meeting_dir / "meeting-info.json")
    transcript_raw = _read_json(meeting_dir / "transcript.json")
    summary_raw = _read_json(meeting_dir / "summary.json")
    speakers_raw = _read_json(meeting_dir / "speakers.json")
    speaker_meta_raw = _read_json(meeting_dir / "speaker-meta.json")
    events_raw = _read_json(meeting_dir / "events.json")

    title = info_raw.get("title", "")
    meeting_type = classify_meeting(title)
    customer = extract_customer_name(title, meeting_type)
    topics = summary_raw.get("topics", [])
    module = infer_product_module(title, topics)

    utterances = [Utterance(**u) for u in transcript_raw.get("data", [])]
    speakers = [SpeakerTurn(**s) for s in speakers_raw]
    events = [PlatformEvent(**e) for e in events_raw]
    key_moments = [KeyMoment(**km) for km in summary_raw.get("keyMoments", [])]

    return Meeting(
        meeting_id=meeting_id,
        info=MeetingInfo(**info_raw),
        summary=MeetingSummary(
            summary=summary_raw.get("summary", ""),
            actionItems=summary_raw.get("actionItems", []),
            topics=topics,
            overallSentiment=summary_raw.get("overallSentiment", "unknown"),
            sentimentScore=summary_raw.get("sentimentScore", 0.0),
            keyMoments=key_moments,
            meetingId=summary_raw.get("meetingId", meeting_id),
        ),
        utterances=utterances,
        speakers=speakers,
        speaker_meta={str(k): v for k, v in speaker_meta_raw.items()},
        events=events,
        meeting_type=meeting_type,
        customer_name=customer,
        product_module=module,
    )


def load_all_meetings(dataset_path: Path | None = None) -> list[Meeting]:
    root = dataset_path or DEFAULT_DATASET_PATH
    if not root.exists():
        raise FileNotFoundError(f"Dataset not found at {root}")

    meetings: list[Meeting] = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            meetings.append(load_meeting(entry))
    return meetings


def format_transcript_dialogue(meeting: Meeting) -> str:
    lines = []
    for u in meeting.utterances:
        lines.append(f"[{u.time:.0f}s] {u.speaker_name}: {u.sentence}")
    return "\n".join(lines)


def parse_action_item(raw: str) -> tuple[str, str]:
    if ":" in raw:
        owner, task = raw.split(":", 1)
        return owner.strip(), task.strip()
    return "Unassigned", raw.strip()
