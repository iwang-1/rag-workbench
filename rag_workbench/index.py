from __future__ import annotations

import numpy as np

from .embed import HashingEmbedder


class VectorIndex:
    """In-memory cosine-similarity index with plain top-k and max-marginal-relevance search."""

    def __init__(self, embedder=None):
        self.embedder = embedder or HashingEmbedder()
        self.items: list[tuple[str, str]] = []  # (id, text)
        self._vecs = np.zeros((0, 0))

    def add(self, items: list[tuple[str, str]]) -> None:
        if not items:
            return
        vecs = self.embedder.embed([t for _, t in items])
        self._vecs = vecs if not len(self.items) else np.vstack([self._vecs, vecs])
        self.items += list(items)

    def search(self, query: str, k: int = 4) -> list[tuple[str, float]]:
        """Top-k ids by cosine similarity, highest first."""
        sims = self._sims(query)
        return [(self.items[i][0], float(sims[i])) for i in np.argsort(-sims, kind="stable")[:k]]

    def mmr(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5) -> list[tuple[str, float]]:
        """Max marginal relevance: repeatedly pick the candidate maximising
        ``lambda * sim(query, d) - (1 - lambda) * max sim(d, already picked)``.

        ``lambda_mult=1`` is plain similarity; lower values trade relevance for diversity.
        """
        sims = self._sims(query)
        cand = list(np.argsort(-sims, kind="stable")[:fetch_k])
        picked: list[int] = []
        while cand and len(picked) < k:
            def score(i):
                redundancy = max((float(self._vecs[i] @ self._vecs[j]) for j in picked), default=0.0)
                return lambda_mult * sims[i] - (1 - lambda_mult) * redundancy
            best = max(cand, key=score)
            picked.append(best)
            cand.remove(best)
        return [(self.items[i][0], float(sims[i])) for i in picked]

    def _sims(self, query: str) -> np.ndarray:
        if not self.items:
            raise ValueError("index is empty")
        return self._vecs @ self.embedder.embed([query])[0]
