from __future__ import annotations

from typing import List

from .chunker import ChunkRecord


def build_embeddings(embedding_model: object, chunk_records: List[ChunkRecord], batch_size: int = 64) -> List[List[float]]:
    if not chunk_records:
        return []

    texts = [item.text for item in chunk_records]
    vectors: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        batch_texts = texts[start:end]
        encoded = embedding_model.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for row in encoded:
            vectors.append(row.tolist())

    return vectors
