import pytest

from rag_workbench.evaluate import evaluate, score


def test_score_counts_coverage_mrr_and_repeats():
    facets = [["a", "a2"], ["b"]]
    s = score(["x", "a", "a2"], facets, 3)
    assert s["coverage"] == 0.5 and s["mrr"] == 0.5 and s["redundancy"] == pytest.approx(1 / 3)
    full = score(["a", "b", "x"], facets, 3)
    assert full == {"coverage": 1.0, "mrr": 1.0, "redundancy": 0.0}
    assert score(["x", "y"], facets, 2) == {"coverage": 0.0, "mrr": 0.0, "redundancy": 0.0}


def test_bundled_eval_set_runs_and_mmr_reduces_redundancy():
    res = evaluate(k=3)
    sim, mmr = res["similarity"], res["mmr(lambda=0.5)"]
    assert sim["mrr"] > 0.9  # the lexical baseline finds a relevant passage first on this set
    assert mmr["redundancy"] <= sim["redundancy"]
