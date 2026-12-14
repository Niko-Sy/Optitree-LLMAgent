from __future__ import annotations

from typing import List


def rerank_chunks(cross_encoder: object, query: str, chunks: List[str], top_k: int) -> List[str]:
    if not chunks:
        return []

    pairs = [(query, chunk) for chunk in chunks]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda item: item[1], reverse=True)
    return [chunk for chunk, _ in ranked[: max(1, top_k)]]
