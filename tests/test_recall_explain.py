"""recall_explain: the recall funnel must be observable.

A miss has three different causes — nothing stored, stored-but-filtered
(state/access/belief), or scored-but-below-min_score — and each implies a
different fix. recall_explain counts every stage without changing
retrieval semantics.
"""

from __future__ import annotations

from pathlib import Path

from hakua_memory.composite import CompositeMemory


def test_funnel_reports_hit_path(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "explain")
    try:
        cm.remember("Alice works at Google as a software engineer")
        report = cm.ebbinghaus.recall_explain("Where does Alice work?")
        assert report["outcome"] == "hit"
        funnel = report["funnel"]
        assert funnel["total_rows"] == 1
        assert funnel["state_survivors"] == 1
        assert funnel["scored"] >= 1
        assert funnel["returned"] >= 1
        assert funnel["returned"] <= funnel["scored"]
    finally:
        cm.close()


def test_funnel_separates_nothing_scored(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "explain")
    try:
        cm.remember("Completely unrelated content about gardening tools")
        report = cm.ebbinghaus.recall_explain("quantum entanglement")
        funnel = report["funnel"]
        # Row exists and survives state filters, but nothing scores against
        # the query — distinguishable from an empty store by total_rows.
        assert funnel["total_rows"] == 1
        assert funnel["state_survivors"] == 1
        assert funnel["returned"] == 0
    finally:
        cm.close()


def test_funnel_empty_store(tmp_path: Path) -> None:
    cm = CompositeMemory(tmp_path / "explain")
    try:
        report = cm.ebbinghaus.recall_explain("anything at all")
        funnel = report["funnel"]
        assert funnel["total_rows"] == 0
        assert report["outcome"] == "miss"
    finally:
        cm.close()
