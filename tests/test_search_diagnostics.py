"""Retrieval-path diagnostics: silent embedding fallback must be observable.

Motivated by operational incidents in comparable memory systems where a broken
embedding path (missing numpy in the serving venv, an over-length batch item
killing the embedding server) kept returning lexical-only results, so every
consumer read "results exist" as "the vector path is healthy". These tests pin
the contract that each search now reports which path answered and why.
"""

from __future__ import annotations

from pathlib import Path

from hakua_memory.composite import CompositeMemory


def _identity():
    from hakua_memory.semantic_graph.embedding.base import EmbeddingModelIdentity

    return EmbeddingModelIdentity(
        provider="demo",
        model="diagnostics",
        revision="1",
        dimensions=8,
        serializer_version=1,
    )


def _seed_nodes(cm: CompositeMemory) -> None:
    cm.add_node({
        "node_id": "diag-1",
        "node_type": "Claim",
        "label": "Release schedule",
        "summary": "The release is planned for September 30, 2026.",
        "status": "asserted",
        "confidence": 0.9,
        "salience": 0.8,
    })
    cm.add_node({
        "node_id": "diag-2",
        "node_type": "Claim",
        "label": "Budget decision",
        "summary": "The budget was approved for Q3.",
        "status": "asserted",
        "confidence": 0.7,
        "salience": 0.6,
    })


def test_no_backend_reports_skip_reason(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "diag")
    try:
        _seed_nodes(cm)
        _results, diag = cm.search_with_diagnostics("release schedule", backend=None)
        assert diag["retrieval_path"] == "lexical_fallback"
        assert diag["embedding"]["status"] == "skipped"
        assert diag["embedding"]["reason"] == "no_backend"
        assert diag["lexical_candidates"] >= 1
    finally:
        cm.close()


def test_broken_backend_reports_error_not_silence(tmp_path: Path) -> None:
    from hakua_memory.semantic_graph.embedding.fake import (
        DeterministicFakeEmbeddingBackend,
    )

    cm = CompositeMemory(tmp_path / "diag")
    try:
        _seed_nodes(cm)
        backend = DeterministicFakeEmbeddingBackend(
            identity=_identity(),
            vectors={},
            fail_on_embed=True,
        )
        results, diag = cm.search_with_diagnostics("release schedule", backend=backend)
        # Lexical results still flow — but the failure is now observable.
        assert diag["retrieval_path"] == "lexical_fallback"
        assert diag["embedding"]["status"] == "error"
        assert diag["embedding"]["reason"] == "embed_failed"
        assert "EmbeddingBackendError" in diag["embedding"]["error"]
        assert isinstance(results, list)
    finally:
        cm.close()


def test_healthy_hybrid_reports_hybrid_path(tmp_path: Path) -> None:
    from hakua_memory.semantic_graph.embedding.fake import (
        DeterministicFakeEmbeddingBackend,
    )
    from hakua_memory.semantic_graph.embedding.serializer import (
        serialize_embedding_query,
    )

    cm = CompositeMemory(tmp_path / "diag")
    try:
        _seed_nodes(cm)
        # The fake backend keys vectors by the *serialized* query text, and the
        # dense index is empty in this fixture — both facts the diagnostics must
        # surface explicitly rather than silently folding into lexical results.
        serialized_query = serialize_embedding_query("release schedule")
        backend = DeterministicFakeEmbeddingBackend(
            identity=_identity(),
            vectors={
                serialized_query: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
        )
        _results, diag = cm.search_with_diagnostics("release schedule", backend=backend)
        assert diag["retrieval_path"] in {"lexical_fallback", "hybrid"}
        assert diag["embedding"]["status"] == "ok"
        assert diag["embedding"]["reason"] in {"", "no_dense_hits"}
        assert diag["dense_eligible_nodes"] >= 1
    finally:
        cm.close()


def test_speculative_reports_gate_and_path(tmp_path: Path) -> None:
    from hakua_memory.semantic_graph.embedding.fake import (
        DeterministicFakeEmbeddingBackend,
    )

    cm = CompositeMemory(tmp_path / "diag")
    try:
        _seed_nodes(cm)
        backend = DeterministicFakeEmbeddingBackend(
            identity=_identity(),
            vectors={},
        )
        # min_top_score=0.0 forces early-accept whenever lexical hits exist.
        _results, diag = cm.search_with_diagnostics(
            "release schedule",
            backend=backend,
            speculative=True,
            min_top_score=0.0,
        )
        assert diag["retrieval_path"] == "lexical_early_accept"
        assert diag["embedding"]["status"] == "skipped"
        assert diag["embedding"]["reason"] == "early_accept"
        gate = diag["speculative_gate"]
        assert gate["min_top_score"] == 0.0
        assert gate["margin_threshold"] == 0.0
        assert isinstance(diag["speculative_early_accept"], bool)
    finally:
        cm.close()


def test_plain_search_unchanged(tmp_path: Path) -> None:
    """Existing search() callers see no shape change."""
    cm = CompositeMemory(tmp_path / "diag")
    try:
        _seed_nodes(cm)
        results = cm.search("release schedule")
        assert results
        assert all("retrieval_path" not in r for r in results)
    finally:
        cm.close()
