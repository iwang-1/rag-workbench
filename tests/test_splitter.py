import pytest

from rag_workbench import recursive_split

TEXT = ("Retrieval augmented generation grounds a model in documents.\n\n"
        "Chunking decides what can be retrieved. Too large and the signal is diluted; too small and context is lost.\n"
        "Overlap keeps a sentence that straddles a boundary retrievable from either side. ") * 6


@pytest.mark.parametrize("size,overlap", [(80, 0), (120, 20), (200, 40), (500, 50)])
def test_chunks_respect_size_and_are_nonempty(size, overlap):
    chunks = recursive_split(TEXT, size, overlap)
    assert chunks and all(0 < len(c) <= size for c in chunks)


def test_no_text_lost_without_overlap():
    chunks = recursive_split(TEXT, 100, 0)
    assert " ".join(" ".join(chunks).split()) == " ".join(TEXT.split())


def test_overlap_repeats_text_across_boundaries():
    chunks = recursive_split(TEXT, 120, 30)
    assert any(b.split()[0] in a for a, b in zip(chunks, chunks[1:]))
    no_overlap = recursive_split(TEXT, 120, 0)
    assert len(chunks) >= len(no_overlap)


def test_short_text_is_a_single_chunk_and_empty_is_empty():
    assert recursive_split("hello world", 100, 10) == ["hello world"]
    assert recursive_split("   ", 100, 10) == []


def test_prefers_paragraph_boundaries():
    a, b = "alpha " * 10, "beta " * 10
    assert recursive_split(f"{a.strip()}\n\n{b.strip()}", 70, 0) == [a.strip(), b.strip()]


def test_overlong_word_is_hard_cut():
    chunks = recursive_split("x" * 250, 100, 0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_bad_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        recursive_split("text", size, overlap)
