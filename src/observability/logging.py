from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | request_id=%(request_id)s | %(message)s",
    )


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


def new_request_id() -> str:
    rid = str(uuid.uuid4())[:8]
    request_id_var.set(rid)
    return rid


class PipelineTimer:
    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.start = 0.0
        self.duration_ms = 0.0

    def __enter__(self) -> PipelineTimer:
        self.start = time.time()
        return self

    def __exit__(self, *args: object) -> None:
        self.duration_ms = round((time.time() - self.start) * 1000, 2)
