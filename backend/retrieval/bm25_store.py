import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Store:
    """Keyword index. rank-bm25 cannot add documents, so we rebuild it (fast) on every change."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.ids: list[int] = []
        self.tokens: list[list[str]] = []
        self.bm25: BM25Okapi | None = None

    def _build(self) -> None:
        self.bm25 = BM25Okapi(self.tokens) if any(self.tokens) else None

    def rebuild(self, chunks: list[tuple[int, str]]) -> None:
        self.ids = [chunk_id for chunk_id, _ in chunks]
        self.tokens = [tokenize(text) for _, text in chunks]
        self._build()
        self.save()

    def save(self) -> None:
        if not self.ids:
            self.path.unlink(missing_ok=True)
            return
        staging = self.path.with_suffix(".tmp")
        try:
            staging.write_text(json.dumps({"ids": self.ids, "tokens": self.tokens}), encoding="utf-8")
            staging.replace(self.path)
        finally:
            staging.unlink(missing_ok=True)

    def load(self) -> bool:
        if not self.path.exists():
            self.ids, self.tokens, self.bm25 = [], [], None
            return False
        data = json.loads(self.path.read_text(encoding="utf-8"))
        ids, tokens = data["ids"], data["tokens"]
        if not (isinstance(ids, list) and all(type(i) is int for i in ids)
                and isinstance(tokens, list) and len(ids) == len(tokens)
                and all(isinstance(row, list) and all(isinstance(t, str) for t in row) for row in tokens)):
            raise ValueError("Invalid BM25 index format")
        self.ids, self.tokens = ids, tokens
        self._build()
        return True

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(scores)[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]