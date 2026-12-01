import pytest

from app.u3_chunking import CHUNK_WORDS, OVERLAP_WORDS, chunk_text


def test_declared_configuration():
    assert (CHUNK_WORDS, OVERLAP_WORDS) == (32, 6)


def test_chunk_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words))
    assert all(len(c.split()) <= CHUNK_WORDS for c in chunks)
    # consecutive chunks share exactly OVERLAP_WORDS words
    for a, b in zip(chunks, chunks[1:]):
        assert a.split()[-OVERLAP_WORDS:] == b.split()[:OVERLAP_WORDS]
    # every word appears in some chunk and the last chunk ends with the last word
    assert set(" ".join(chunks).split()) == set(words)
    assert chunks[-1].split()[-1] == "w99"


def test_short_text_is_one_chunk():
    assert chunk_text("hola mundo") == ["hola mundo"]


def test_exact_window_has_no_trailing_duplicate():
    assert len(chunk_text(" ".join(["x"] * CHUNK_WORDS))) == 1


@pytest.mark.parametrize("value", ["", "   \n\t "])
def test_blank_text_gives_no_chunks(value):
    assert chunk_text(value) == []


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=5, overlap_words=5)
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=0, overlap_words=0)
