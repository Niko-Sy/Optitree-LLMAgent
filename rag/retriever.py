from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence, Tuple

from .chunker import ChunkRecord


_FAULT_CODE_RE = re.compile(r"[A-Za-z]\d{5}(?:\s*[（(][A-Za-z][)）])?")  # matches F01611 and F01611(A)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。？！.!?])\s*")
_SEED_KEYWORD_RE = re.compile(r"原因|建议|处理|措施|检查")


def classify_chunk_records(records: Sequence[ChunkRecord]) -> Tuple[List[ChunkRecord], List[ChunkRecord]]:
    fault_code_chunks: List[ChunkRecord] = []
    general_context_chunks: List[ChunkRecord] = []

    for record in records:
        if _FAULT_CODE_RE.search(record.text):
            fault_code_chunks.append(record)
        else:
            general_context_chunks.append(record)

    return fault_code_chunks, general_context_chunks


def exact_match_chunks(query: str, records: Sequence[ChunkRecord]) -> List[ChunkRecord]:
    return [record for record in records if query and query in record.text]


def dedupe_chunk_records(records: Iterable[ChunkRecord]) -> List[ChunkRecord]:
    seen = set()
    output: List[ChunkRecord] = []
    for record in records:
        if record.index in seen:
            continue
        seen.add(record.index)
        output.append(record)
    return output


def build_chunk_index_map(records: Sequence[ChunkRecord]) -> Dict[int, ChunkRecord]:
    return {record.index: record for record in records}


def expand_with_neighbors(hits: Sequence[ChunkRecord], all_records: Sequence[ChunkRecord]) -> List[ChunkRecord]:
    if not hits:
        return []
    by_index = build_chunk_index_map(all_records)
    expanded: List[ChunkRecord] = []
    for record in hits:
        expanded.append(record)
        left = by_index.get(record.index - 1)
        right = by_index.get(record.index + 1)
        if left is not None:
            expanded.append(left)
        if right is not None:
            expanded.append(right)
    return dedupe_chunk_records(expanded)


def extract_seed_queries(records: Sequence[ChunkRecord]) -> List[str]:
    seeds: List[str] = []
    for record in records:
        sentences = [item.strip() for item in _SENTENCE_SPLIT_RE.split(record.text) if item.strip()]
        for sentence in sentences:
            if _SEED_KEYWORD_RE.search(sentence):
                seeds.append(sentence)
    return seeds
