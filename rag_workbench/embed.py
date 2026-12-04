"""A deterministic, dependency-free embedder so retrieval can be tested offline."""
from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Signed feature hashing of word unigrams and bigrams into ``dim`` dimensions, L2-normalised.

    It is a lexical baseline, not a semantic model: texts match when they share words. Swap in a neural
    embedder by passing any object with ``embed(texts) -> (n, d) array of unit vectors`` to ``VectorIndex``.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for row, text in enumerate(texts):
            words = _WORD.findall(text.lower())
            for feat in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)
