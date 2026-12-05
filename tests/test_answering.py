from __future__ import annotations

from src import answering
from src.indexing import RetrievedChunk
from src.ollama_client import OllamaModelSelection


def sample_chunk(score: float = 0.7) -> RetrievedChunk:
    return RetrievedChunk(
        text="Corporate onboarding requires a certificate of incorporation.",
        metadata={
            "source_file": "corporate_kyc_onboarding_policy.pdf",
            "page_number": 1,
            "chunk_id": "corporate_kyc_onboarding_policy-chunk-002",
        },
        relevance_score=score,
        distance=0.6,
    )


def prepare(monkeypatch, chunk: RetrievedChunk) -> None:
    monkeypatch.setattr(answering, "retrieve_relevant_chunks", lambda **kwargs: [chunk])
    monkeypatch.setattr(
        answering,
        "select_ollama_model",
        lambda preferred_model=None: OllamaModelSelection(
            selected_model="local-test",
            available_models=["local-test"],
            ollama_available=True,
            message="Local test model",
        ),
    )


def test_rag_exposes_only_citations_present_in_model_answer(monkeypatch):
    chunk = sample_chunk()
    prepare(monkeypatch, chunk)
    monkeypatch.setattr(
        answering,
        "generate_with_ollama",
        lambda **kwargs: "A certificate is required. [1]",
    )

    result = answering.answer_rag_synthesis("What documents are required?")

    assert result.mode == answering.RAG_MODE
    assert result.citations == [chunk.citation]
    assert not result.refused


def test_missing_exact_citation_uses_direct_excerpts(monkeypatch):
    chunk = sample_chunk()
    prepare(monkeypatch, chunk)
    monkeypatch.setattr(
        answering, "generate_with_ollama", lambda **kwargs: "A certificate is required.")

    result = answering.answer_rag_synthesis("What documents are required?")

    assert result.mode == answering.STRICT_MODE
    assert result.citations == [chunk.citation]
    assert "model response had no valid retrieved citation" in result.message
    assert chunk.text in result.answer


def test_invented_source_id_blocks_model_answer(monkeypatch):
    chunk = sample_chunk()
    prepare(monkeypatch, chunk)
    monkeypatch.setattr(
        answering,
        "generate_with_ollama",
        lambda **kwargs: "A certificate is required [1]. Approval is automatic [5].",
    )

    result = answering.answer_rag_synthesis("What documents are required?")

    assert result.mode == answering.STRICT_MODE
    assert "model response had no valid retrieved citation" in result.message


def test_weak_evidence_refuses_before_model_call(monkeypatch):
    chunk = sample_chunk(score=0.2)
    prepare(monkeypatch, chunk)

    def should_not_generate(**kwargs):
        raise AssertionError("A weak retrieval result must not reach the model")

    monkeypatch.setattr(answering, "generate_with_ollama", should_not_generate)

    result = answering.answer_rag_synthesis("What is the cafeteria menu?")

    assert result.refused
    assert result.citations == []
