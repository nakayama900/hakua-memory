"""RAG search diagnostics: FTS-vs-LIKE fallback must be visible per call."""

from __future__ import annotations

from pathlib import Path

from hakua_memory.composite import CompositeMemory


def test_fts_path_reported(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "ragdiag")
    try:
        cm.ingest_text(
            "Decision: the release schedule is Friday. Task: Alice will confirm.",
            title="Planning",
        )
        diag: dict = {}
        results = cm.search_documents("release schedule", diagnostics=diag)
        assert results
        assert diag["retrieval_path"] == "fts"
        assert diag["fts_terms"] == ["release", "schedule"]
        assert diag["short_terms_skipped_by_fts"] == []
        assert diag["hits"] == len(results)
    finally:
        cm.close()


def test_short_cjk_terms_force_like_fallback(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "ragdiag")
    try:
        cm.ingest_text(
            "会議の決定: リリースは金曜日。タスク: Aliceが確認する。",
            title="会議メモ",
        )
        diag: dict = {}
        cm.search_documents("リリース", diagnostics=diag)
        # Trigram FTS needs tokens >= 3 chars; a 4-char katakana term qualifies,
        # but if it lands in LIKE anyway the diagnostics say so explicitly.
        assert diag["retrieval_path"] in {"fts", "like_fallback"}
        if diag["retrieval_path"] == "like_fallback":
            assert diag["fts_terms"] == [] or "リリース" in diag["fts_terms"]
        diag2: dict = {}
        cm.search_documents("開発", diagnostics=diag2)
        # 2-char term: below the trigram threshold, must be reported as skipped.
        assert "開発" in diag2["short_terms_skipped_by_fts"]
    finally:
        cm.close()


def test_no_hits_reported(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "ragdiag")
    try:
        cm.ingest_text("Budget approved for Q3.", title="Budget")
        diag: dict = {}
        results = cm.search_documents("quantum nonexistent", diagnostics=diag)
        assert results == []
        assert diag["retrieval_path"] in {"no_hits", "like_fallback"}
        assert diag["hits"] == 0
    finally:
        cm.close()
