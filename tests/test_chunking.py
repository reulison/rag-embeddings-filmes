from app.chunking import chunk_text


def test_chunk_text_preserves_overlap() -> None:
    text = " ".join(f"t{i}" for i in range(30))
    chunks = chunk_text(text, chunk_size=10, overlap=2)

    assert len(chunks) == 4
    assert chunks[1].split()[:2] == chunks[0].split()[-2:]


def test_chunk_text_rejects_invalid_overlap() -> None:
    try:
        chunk_text("abc", chunk_size=10, overlap=10)
    except ValueError as exc:
        assert "chunk_overlap" in str(exc)
    else:
        raise AssertionError("expected ValueError")

