"""Score retrieval strategies on a small labeled set: python -m rag_workbench [--k 3]"""
from __future__ import annotations

import argparse
import json
import os

from .index import VectorIndex

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "data", "eval.json")


def score(ranked: list[str], facets: list[list[str]], k: int) -> dict:
    """``facets`` lists the independent facts a good answer needs; each is a set of acceptable passage ids.

    * coverage: share of facets with at least one acceptable passage in the top k
    * mrr: reciprocal rank of the first acceptable passage for any facet
    * redundancy: share of the top k that repeat a facet an earlier result already covered
    """
    top = ranked[:k]
    covered, repeats = set(), 0
    for pid in top:
        hit = {i for i, f in enumerate(facets) if pid in f}
        if hit and hit <= covered:
            repeats += 1
        covered |= hit
    first = next((r for r, pid in enumerate(ranked, 1) if any(pid in f for f in facets)), None)
    return {"coverage": len(covered) / len(facets), "mrr": 1 / first if first else 0.0, "redundancy": repeats / k}


def evaluate(path: str = DEFAULT, k: int = 3, embedder=None, lambda_mult: float = 0.5) -> dict[str, dict]:
    data = json.load(open(path))
    idx = VectorIndex(embedder)
    idx.add([(p["id"], p["text"]) for p in data["passages"]])
    strategies = {
        "similarity": lambda q: [i for i, _ in idx.search(q, k)],
        f"mmr(lambda={lambda_mult})": lambda q: [i for i, _ in idx.mmr(q, k, fetch_k=10, lambda_mult=lambda_mult)],
    }
    results = {}
    for name, fn in strategies.items():
        rows = [score(fn(q["q"]), q["facets"], k) for q in data["queries"]]
        results[name] = {m: sum(r[m] for r in rows) / len(rows) for m in rows[0]}
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--data", default=DEFAULT)
    args = ap.parse_args(argv)
    print(f"{'strategy':<18}{'coverage@k':>12}{'mrr':>8}{'redundancy@k':>14}   (k={args.k})")
    for name, m in evaluate(args.data, args.k).items():
        print(f"{name:<18}{m['coverage']:>12.3f}{m['mrr']:>8.3f}{m['redundancy']:>14.3f}")
    return 0
