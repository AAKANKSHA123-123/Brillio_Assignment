from __future__ import annotations

from pathlib import Path

from .config import EVAL_QUERIES_PATH
from .ingestion.pipeline import IngestionPipeline
from .repository import MeetingRepository
from .retrieval.hybrid import HybridRetrievalService
from .retrieval.vector_store import ChunkVectorStore


class AppServices:
    def __init__(self, dataset_path: Path | None = None) -> None:
        self.repository = MeetingRepository(dataset_path)
        self.vector_store = ChunkVectorStore()
        self._hybrid: HybridRetrievalService | None = None
        self._indexed = False

    def bootstrap(self) -> None:
        self.repository.load()
        chunks = self.repository.ingestion_pipeline.chunks
        self.vector_store.build(chunks)
        self._hybrid = HybridRetrievalService(self.repository, self.vector_store)
        self._indexed = True

    @property
    def hybrid(self) -> HybridRetrievalService:
        if not self._hybrid:
            self.bootstrap()
        return self._hybrid  # type: ignore[return-value]

    def reindex(self) -> dict[str, object]:
        result = self.repository.reingest()
        chunks = self.repository.ingestion_pipeline.chunks
        self.vector_store.build(chunks)
        self._indexed = True
        result["vector_chunks_indexed"] = self.vector_store.chunk_count
        return result

    @property
    def eval_queries_path(self) -> Path:
        return EVAL_QUERIES_PATH


_services: AppServices | None = None


def get_services() -> AppServices:
    global _services
    if _services is None:
        _services = AppServices()
        _services.bootstrap()
    return _services
