"""Vector coverage audit: silent vector loss must be countable."""

from __future__ import annotations

from pathlib import Path

from hakua_memory.composite import CompositeMemory
from hakua_memory.semantic_graph.coverage import audit_embedding_coverage


def _seed(cm: CompositeMemory) -> None:
    cm.add_node({
        "node_id": "cov-1",
        "node_type": "Claim",
        "label": "Covered claim",
        "summary": "This claim has a current embedding vector.",
        "status": "asserted",
        "confidence": 0.9,
        "salience": 0.8,
    })
    cm.add_node({
        "node_id": "cov-2",
        "node_type": "Claim",
        "label": "Bare claim",
        "summary": "This claim never received an embedding.",
        "status": "asserted",
        "confidence": 0.7,
        "salience": 0.6,
    })
    cm.add_node({
        "node_id": "cov-3",
        "node_type": "Claim",
        "label": "Excluded claim",
        "summary": "Retracted [REDACTED] content is excluded by policy.",
        "status": "retracted",
        "confidence": 0.5,
        "salience": 0.4,
    })


def test_coverage_flags_missing_vectors(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "cov")
    try:
        _seed(cm)
        report = audit_embedding_coverage(cm.semantic)
        # cov-3 is excluded (retracted status); cov-1 and cov-2 are eligible.
        assert report["eligible_nodes"] == 2
        assert report["excluded_by_policy"] == 1
        # No namespace exists yet -> every eligible node is missing vectors.
        assert report["missing_vectors"] == 2
        assert report["healthy"] is False
    finally:
        cm.close()


def test_coverage_detects_current_vector(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "cov")
    try:
        _seed(cm)
        from hakua_memory.semantic_graph.embedding.base import (
            EmbeddingModelIdentity,
        )
        from hakua_memory.semantic_graph.embedding.serializer import (
            serialize_embedding_node,
            source_text_hash,
        )

        node = cm.semantic.get_node("cov-1")
        assert node is not None
        text = serialize_embedding_node(node)
        cm.semantic.upsert_node_embedding(
            node_id="cov-1",
            identity=EmbeddingModelIdentity(
                provider="demo", model="cov", revision="1",
                dimensions=2, serializer_version=1,
            ),
            vector=[1.0, 0.0],
            source_text_hash=source_text_hash(text),
        )
        report = audit_embedding_coverage(cm.semantic)
        ns = report["namespaces"]["demo:cov:1:d2:s1"]
        assert ns["with_current_vector"] == 1
        assert ns["missing_vectors"] == 1
        assert report["healthy"] is False
    finally:
        cm.close()


def test_coverage_detects_stale_hash_after_edit(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "cov")
    try:
        _seed(cm)
        from hakua_memory.semantic_graph.embedding.base import (
            EmbeddingModelIdentity,
        )
        from hakua_memory.semantic_graph.embedding.serializer import (
            serialize_embedding_node,
            source_text_hash,
        )

        node = cm.semantic.get_node("cov-1")
        assert node is not None
        identity = EmbeddingModelIdentity(
            provider="demo", model="cov", revision="1",
            dimensions=2, serializer_version=1,
        )
        cm.semantic.upsert_node_embedding(
            node_id="cov-1",
            identity=identity,
            vector=[1.0, 0.0],
            source_text_hash=source_text_hash(serialize_embedding_node(node)),
        )
        # Semantic edit (summary grows past the 1.1x merge guard): upsert_node
        # purges node_embeddings, so the audit reports the node as missing a
        # vector — the actionable "needs re-embed" state, never silence.
        node["summary"] = (
            "Edited after embedding — this replacement summary is long enough "
            "to pass the merge guard and counts as a semantic change."
        )
        cm.semantic.upsert_node(node)
        report = audit_embedding_coverage(cm.semantic)
        # The purge removed the only row: the namespace disappears entirely,
        # every eligible node counts as missing, healthy=False.
        assert report["namespaces"] == {}
        assert report["eligible_nodes"] == 2
        assert report["missing_vectors"] == 2
        assert report["healthy"] is False
    finally:
        cm.close()


def test_stats_exposes_coverage(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "cov")
    try:
        _seed(cm)
        stats = cm.stats()
        coverage = stats["semantic_graph"]["embedding_coverage"]
        assert coverage["eligible_nodes"] == 2
        assert coverage["healthy"] is False
    finally:
        cm.close()
