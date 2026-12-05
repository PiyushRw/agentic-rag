import logging
import threading

import numpy as np
from sqlalchemy import select

from backend.config.settings import settings
from backend.database.connection import get_session
from backend.database.models import Chunk
from backend.ingestion.embedder import embed_texts
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.faiss_store import FaissStore

logger = logging.getLogger(__name__)


class IndexUnavailableError(RuntimeError):
    pass


class IndexManager:
    def __init__(self) -> None:
        self.faiss = FaissStore(settings.indexes_dir / "faiss.index")
        self.bm25 = BM25Store(settings.indexes_dir / "bm25.json")
        self._lock = threading.RLock()
        self._ready = True

    def _require_ready(self) -> None:
        if not self._ready:
            raise IndexUnavailableError("Search indexes are unavailable. Restart the backend to retry recovery.")

    # ---- SQLite (source of truth) ----
    @staticmethod
    def _db_chunks() -> list[tuple[int, str]]:
        with get_session() as session:
            rows = session.execute(select(Chunk.id, Chunk.text).order_by(Chunk.id)).all()
        return [(row.id, row.text) for row in rows]

    # ---- lifecycle ----
    def startup(self) -> str:
        """Load persisted indexes; if they disagree with SQLite, rebuild them from SQLite."""
        with self._lock:
            db_ids = {chunk_id for chunk_id, _ in self._db_chunks()}
            try:
                loaded = self.faiss.load() == self.bm25.load()
                consistent = (loaded and self.faiss.ids() == set(self.bm25.ids) == db_ids
                              and self.faiss.count == len(self.bm25.ids) == len(db_ids))
            except (OSError, RuntimeError, ValueError, AttributeError, TypeError, KeyError):
                logger.warning("Could not load persisted indexes; rebuilding from SQLite.")
                consistent = False
            if consistent:
                self._ready = True
                return "loaded"
            logger.warning("Indexes out of sync with SQLite; rebuilding.")
            self.rebuild_from_db()
            return "rebuilt"

    def rebuild_from_db(self) -> None:
        with self._lock:
            self._ready = False
            rows = self._db_chunks()
            self.faiss.reset()
            if rows:
                vectors = embed_texts([text for _, text in rows])
                self.faiss.add([chunk_id for chunk_id, _ in rows], vectors)
                self.faiss.save()
            self.bm25.rebuild(rows)
            self._ready = True

    def recover(self) -> bool:
        try:
            self.rebuild_from_db()
            return True
        except Exception:
            logger.exception("Index recovery failed; search is unavailable until recovery succeeds.")
            return False

    # ---- changes ----
    def add_chunks(self, ids: list[int], vectors: np.ndarray) -> None:
        """Call AFTER the chunks are committed to SQLite."""
        with self._lock:
            self._require_ready()
            self._ready = False
            self.faiss.add(ids, vectors)
            self.faiss.save()
            self.bm25.rebuild(self._db_chunks())
            self._ready = True

    def remove_chunks(self, ids: list[int]) -> None:
        """Call AFTER the chunks are deleted from SQLite."""
        with self._lock:
            self._require_ready()
            self._ready = False
            self.faiss.remove(ids)
            self.faiss.save()
            self.bm25.rebuild(self._db_chunks())
            self._ready = True

    # ---- queries ----
    @property
    def is_empty(self) -> bool:
        with self._lock:
            self._require_ready()
            return self.faiss.count == 0

    def semantic_search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self._lock:
            self._require_ready()
            return self.faiss.search(query_vector, k)

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        with self._lock:
            self._require_ready()
            return self.bm25.search(query, k)


index_manager = IndexManager()