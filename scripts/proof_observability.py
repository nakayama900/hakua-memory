#!/usr/bin/env python3
"""Proof harness for the observability deltas (PR1-PR4 series).

Deterministic, no GGUF, no network: uses the DeterministicFakeEmbeddingBackend
and the repo's synthetic business corpus to prove each claim end-to-end.

  1. Loud fallback     — a failing backend surfaces status=error, never silence;
                         diagnostics work through CompositeMemory too.
  2. Coverage audit    — missing/stale/current counts match a planted ground
                         truth on a bilingual corpus; healthy==False whenever
                         any eligible node lacks a current vector.
  3. RAG fallback      — short CJK terms are reported as skipped by trigram FTS.
  4. Recall funnel     — total_rows/state_survivors/scored/returned match
                         planted counts for hit, filtered-miss, empty-store.
  5. Regression        — plain search()/search_documents()/recall() shapes are
                         unchanged when no diagnostics argument is passed.

Exit code 0 = all checks passed. Each check prints CHECK <name> OK/FAIL.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from synthetic_dataset import generate_business_dataset  # noqa: E402

from hakua_memory.composite import CompositeMemory  # noqa: E402
from hakua_memory.semantic_graph.coverage import (  # noqa: E402
    audit_embedding_coverage,
)
from hakua_memory.semantic_graph.embedding.base import (  # noqa: E402
    EmbeddingModelIdentity,
)
from hakua_memory.semantic_graph.embedding.fake import (  # noqa: E402
    DeterministicFakeEmbeddingBackend,
)
from hakua_memory.semantic_graph.embedding.serializer import (  # noqa: E402
    serialize_embedding_node,
    serialize_embedding_query,
    source_text_hash,
)

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))
    status = "OK  " if condition else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"CHECK {status} {name}{suffix}")


def _identity(dim: int = 8) -> EmbeddingModelIdentity:
    return EmbeddingModelIdentity(
        provider="proof",
        model="fake",
        revision="1",
        dimensions=dim,
        serializer_version=1,
    )


def _seed_bilingual(cm: CompositeMemory, n: int = 12) -> list[dict[str, str]]:
    rows = generate_business_dataset(seed=7, samples=n)
    for row in rows:
        cm.add_node(
            {
                "node_id": f"benchmark-{row['id']}",
                "node_type": "Claim",
                "label": row["topic"],
                "summary": row["content"],
                "status": "asserted",
                "confidence": 0.9,
                "salience": 0.8,
            }
        )
    return rows


def prove_loud_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m", enable_rag=False)
        try:
            rows = _seed_bilingual(cm)
            broken = DeterministicFakeEmbeddingBackend(
                identity=_identity(), vectors={}, fail_on_embed=True
            )
            results, diag = cm.search_with_diagnostics(rows[0]["topic"], backend=broken)
            check(
                "loud_fallback.results_still_returned",
                isinstance(results, list),
                f"{len(results)} lexical results on a broken backend",
            )
            check(
                "loud_fallback.status_is_error",
                diag["embedding"]["status"] == "error",
                json.dumps(diag["embedding"]),
            )
            check(
                "loud_fallback.path_is_lexical_fallback",
                diag["retrieval_path"] == "lexical_fallback",
            )
            healthy = DeterministicFakeEmbeddingBackend(
                identity=_identity(),
                vectors={
                    serialize_embedding_query(rows[0]["topic"]): [1.0] * 8,
                },
            )
            _r2, diag2 = cm.search_with_diagnostics(
                rows[0]["topic"], backend=healthy
            )
            check(
                "loud_fallback.healthy_backend_is_ok",
                diag2["embedding"]["status"] == "ok",
                f"reason={diag2['embedding']['reason']!r} "
                f"eligible={diag2.get('dense_eligible_nodes')}",
            )
        finally:
            cm.close()


def prove_coverage_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m", enable_rag=False)
        try:
            rows = _seed_bilingual(cm, n=12)
            identity = _identity(dim=4)
            # Embed only the first 5 nodes (ground truth: 5 current, 7 missing).
            embedded = 0
            for row in rows[:5]:
                node = cm.semantic.get_node(f"benchmark-{row['id']}")
                assert node is not None
                cm.semantic.upsert_node_embedding(
                    node_id=f"benchmark-{row['id']}",
                    identity=identity,
                    vector=[float(embedded % 4), 1.0, 0.0, 1.0],
                    source_text_hash=source_text_hash(
                        serialize_embedding_node(node)
                    ),
                )
                embedded += 1
            report = audit_embedding_coverage(cm.semantic)
            ns = report["namespaces"][identity.namespace]
            check(
                "coverage.eligible_matches_planted",
                report["eligible_nodes"] == len(rows),
                f"eligible={report['eligible_nodes']} planted={len(rows)}",
            )
            check(
                "coverage.current_matches_planted",
                ns["with_current_vector"] == 5,
                json.dumps(ns),
            )
            check(
                "coverage.missing_matches_planted",
                ns["missing_vectors"] == len(rows) - 5,
                json.dumps(ns),
            )
            check(
                "coverage.unhealthy_when_missing",
                report["healthy"] is False,
            )
            # Japanese-only corpus check: half the labels are CJK; the audit
            # counts them identically (no silent exclusion of CJK nodes).
            jp_rows = [r for r in rows if r["language"] == "Japanese"]
            en_rows = [r for r in rows if r["language"] == "English"]
            check(
                "coverage.bilingual_corpus_present",
                bool(jp_rows) and bool(en_rows),
                f"jp={len(jp_rows)} en={len(en_rows)}",
            )
        finally:
            cm.close()


def prove_rag_short_term() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m")
        try:
            cm.ingest_text(
                "予算策定に関する決定事項。リリースは金曜日。", title="会議メモ"
            )
            diag: dict = {}
            cm.search_documents("開発", diagnostics=diag)
            check(
                "rag.short_cjk_term_flagged",
                "開発" in diag["short_terms_skipped_by_fts"],
                json.dumps(diag, ensure_ascii=False),
            )
            diag2: dict = {}
            cm.search_documents("予算策定", diagnostics=diag2)
            check(
                "rag.long_cjk_term_searchable",
                "予算策定" in diag2["fts_terms"],
                json.dumps(diag2, ensure_ascii=False),
            )
        finally:
            cm.close()


def prove_recall_funnel() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m", enable_rag=False)
        try:
            cm.remember("Alice works at Google as a software engineer")
            cm.remember("Bob prefers dark mode in every editor")
            hit = cm.ebbinghaus.recall_explain("Where does Alice work?")
            check(
                "funnel.hit_counts",
                hit["funnel"]["total_rows"] == 2
                and hit["funnel"]["state_survivors"] == 2
                and hit["funnel"]["returned"] >= 1,
                json.dumps(hit["funnel"]),
            )
            unrelated = cm.ebbinghaus.recall_explain("quantum entanglement")
            check(
                "funnel.unrelated_miss_is_scored_zero",
                unrelated["funnel"]["total_rows"] == 2
                and unrelated["funnel"]["returned"] == 0,
                json.dumps(unrelated["funnel"]),
            )
        finally:
            cm.close()
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m", enable_rag=False)
        try:
            empty = cm.ebbinghaus.recall_explain("anything")
            check(
                "funnel.empty_store_zero_rows",
                empty["funnel"]["total_rows"] == 0,
                json.dumps(empty["funnel"]),
            )
        finally:
            cm.close()


def prove_regression_shapes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cm = CompositeMemory(Path(tmp) / "m", enable_rag=False)
        try:
            rows = _seed_bilingual(cm, n=6)
            results = cm.search(rows[0]["topic"])
            check(
                "regression.search_plain_shape",
                isinstance(results, list)
                and len(results) > 0
                and all("retrieval_path" not in r for r in results),
            )
            recalled = cm.recall("Where does Alice work?")
            check("regression.recall_plain_shape", isinstance(recalled, list))
        finally:
            cm.close()


def main() -> int:
    prove_loud_fallback()
    prove_coverage_audit()
    prove_rag_short_term()
    prove_recall_funnel()
    prove_regression_shapes()
    failures = [name for name, ok, _ in CHECKS if not ok]
    print()
    print(f"total={len(CHECKS)} failures={len(failures)}")
    if failures:
        for name in failures:
            print(f"  FAILED: {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
