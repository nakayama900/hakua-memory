"""Vector coverage audit for the Semantic Graph store.

Ported from operational practice: after an embedding backend swap or a period
of writes through a degraded path, nodes can lack embeddings in the active
namespace without any error visible from the API. ``audit_embedding_coverage``
counts, per namespace, how many recall-eligible nodes have no vector, have a
stale vector (source text changed since embedding), or are excluded from
embedding by policy — the numbers ``embedding-backfill --dry-run`` reports,
available read-only without a backend.
"""

from __future__ import annotations

from typing import Any

from .embedding.serializer import serialize_embedding_node, source_text_hash


def _embedding_eligible(node: dict[str, Any]) -> bool:
    """Mirror the runtime's embedding-source eligibility policy."""
    if node.get("status") in {"candidate", "rejected", "retracted", "superseded"}:
        return False
    if node.get("node_type") == "Artifact" and str(
        node.get("subtype") or ""
    ).startswith("tool."):
        return False
    try:
        text = serialize_embedding_node(node)
    except ValueError:
        return False
    if "REDACTED" in text:
        return False
    return True


def audit_embedding_coverage(
    store: Any,
    *,
    statuses: tuple[str, ...] | list[str] = ("asserted", "accepted"),
    limit: int = 5000,
) -> dict[str, Any]:
    """Read-only vector coverage report per embedding namespace.

    Returns totals plus, per namespace present in ``node_embeddings``:
    ``with_current_vector``, ``stale_source_hash`` and the overall
    ``missing_vectors`` count over embedding-eligible nodes. ``healthy`` is
    False when any eligible node lacks a current vector in at least one
    namespace — the state that silently degrades hybrid search to lexical.
    """
    nodes = store.list_nodes(limit=limit)
    eligible = 0
    excluded = 0
    eligible_hashes: dict[str, str] = {}
    wanted = set(statuses)
    for node in nodes:
        if not _embedding_eligible(node):
            excluded += 1
            continue
        if str(node.get("status") or "") not in wanted:
            excluded += 1
            continue
        eligible += 1
        eligible_hashes[str(node["node_id"])] = source_text_hash(
            serialize_embedding_node(node)
        )

    with store._connect() as conn:  # noqa: SLF001 - read-only audit helper
        namespaces = [
            str(row["namespace"])
            for row in conn.execute(
                "SELECT DISTINCT namespace FROM node_embeddings ORDER BY namespace"
            ).fetchall()
        ]
        stored: dict[str, dict[str, str]] = {ns: {} for ns in namespaces}
        if namespaces:
            placeholders = ",".join("?" for _ in eligible_hashes) or "''"
            rows = conn.execute(
                "SELECT node_id, namespace, source_text_hash FROM node_embeddings "
                f"WHERE node_id IN ({placeholders})",
                tuple(eligible_hashes),
            ).fetchall()
            for row in rows:
                stored.setdefault(str(row["namespace"]), {})[str(row["node_id"])] = str(
                    row["source_text_hash"]
                )

    per_namespace: dict[str, dict[str, int]] = {}
    any_missing = False
    any_stale = False
    for namespace in namespaces:
        ns_stored = stored.get(namespace, {})
        current = sum(
            1
            for node_id, text_hash in eligible_hashes.items()
            if ns_stored.get(node_id) == text_hash
        )
        stale = sum(
            1
            for node_id, text_hash in eligible_hashes.items()
            if node_id in ns_stored and ns_stored[node_id] != text_hash
        )
        missing = eligible - current - stale
        per_namespace[namespace] = {
            "eligible_nodes": eligible,
            "with_current_vector": current,
            "stale_source_hash": stale,
            "missing_vectors": missing,
        }
        if missing:
            any_missing = True
        if stale:
            any_stale = True

    if not namespaces:
        any_missing = eligible > 0

    return {
        "eligible_nodes": eligible,
        "excluded_by_policy": excluded,
        "namespaces": per_namespace,
        "missing_vectors": (
            max(
                (ns["missing_vectors"] for ns in per_namespace.values()),
                default=eligible,
            )
            if eligible
            else 0
        ),
        "healthy": not (any_missing or any_stale),
    }
