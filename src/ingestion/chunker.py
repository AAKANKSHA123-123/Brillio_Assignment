from __future__ import annotations

from dataclasses import dataclass

from ..models import Meeting, Utterance


@dataclass
class TranscriptChunk:
    chunk_id: str
    meeting_id: str
    text: str
    speaker: str
    time: float
    customer_name: str | None
    meeting_type: str
    product_module: str | None
    chunk_index: int


def chunk_meeting(meeting: Meeting, window_size: int = 3) -> list[TranscriptChunk]:
    chunks: list[TranscriptChunk] = []
    utterances = meeting.utterances
    if not utterances:
        return chunks

    for i in range(0, len(utterances), window_size):
        window: list[Utterance] = utterances[i : i + window_size]
        text = " ".join(u.sentence for u in window)
        first = window[0]
        chunks.append(
            TranscriptChunk(
                chunk_id=f"{meeting.meeting_id}:{i}",
                meeting_id=meeting.meeting_id,
                text=text,
                speaker=first.speaker_name,
                time=first.time,
                customer_name=meeting.customer_name,
                meeting_type=meeting.meeting_type,
                product_module=meeting.product_module,
                chunk_index=i,
            )
        )
    return chunks
