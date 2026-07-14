from app.rag import RAGPipeline


def test_normalize_content_type_ptbr_variants() -> None:
    assert RAGPipeline._normalize_content_type("filme") == "movie"
    assert RAGPipeline._normalize_content_type("série") == "series"
    assert RAGPipeline._normalize_content_type("series") == "series"


def test_normalize_content_type_invalid() -> None:
    try:
        RAGPipeline._normalize_content_type("documentario")
    except ValueError as exc:
        assert "content_type inválido" in str(exc)
    else:
        raise AssertionError("expected ValueError")

