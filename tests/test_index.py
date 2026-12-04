import numpy as np
import pytest

from rag_workbench import HashingEmbedder, VectorIndex

DOCS = [
    ("faiss", "FAISS builds approximate nearest neighbor indexes over dense vectors"),
    ("chroma", "Chroma is an embedding database that stores documents with metadata"),
    ("mmr", "Max marginal relevance rerank retrieved chunks to reduce redundancy"),
    ("cook", "Simmer the tomato sauce slowly with garlic and basil"),
]


def test_embeddings_are_unit_norm_and_deterministic():
    e = HashingEmbedder(256)
    a, b = e.embed(["vector search", "vector search"])
    assert np.allclose(np.linalg.norm(a), 1) and np.array_equal(a, b)
    assert not e.embed([""]).any()  # empty text -> zero vector, no NaN


def test_similar_text_scores_higher_than_unrelated():
    e = HashingEmbedder()
    q, near, far = e.embed(["nearest neighbor vector index", "approximate nearest neighbor index", "tomato garlic basil sauce"])
    assert q @ near > q @ far


def test_search_ranks_the_relevant_document_first():
    idx = VectorIndex()
    idx.add(DOCS)
    top = idx.search("how does faiss find nearest neighbors in vectors", k=2)
    assert top[0][0] == "faiss" and top[0][1] >= top[1][1]


def test_add_is_incremental_and_empty_index_errors():
    idx = VectorIndex()
    with pytest.raises(ValueError):
        idx.search("anything")
    idx.add(DOCS[:2]); idx.add(DOCS[2:])
    assert len(idx.items) == 4 and idx.search("tomato sauce", 1)[0][0] == "cook"


def test_mmr_with_lambda_one_equals_plain_search():
    idx = VectorIndex()
    idx.add(DOCS)
    q = "embedding database for vectors and documents"
    assert [i for i, _ in idx.mmr(q, k=3, lambda_mult=1.0)] == [i for i, _ in idx.search(q, k=3)]


def test_mmr_skips_a_near_duplicate_for_a_diverse_result():
    idx = VectorIndex()
    idx.add([("a", "faiss nearest neighbor vector index search"),
             ("a_dup", "faiss nearest neighbor vector index search engine"),
             ("b", "faiss gpu index training and vector quantization")])
    q = "faiss vector index"
    assert set(i for i, _ in idx.search(q, k=2)) == {"a", "a_dup"}
    assert "a_dup" not in [i for i, _ in idx.mmr(q, k=2, lambda_mult=0.3)]
