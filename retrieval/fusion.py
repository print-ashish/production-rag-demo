"""Reciprocal Rank Fusion for combining dense and sparse rankings."""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists of chunk IDs using RRF."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

    sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_ids[:top_n]
