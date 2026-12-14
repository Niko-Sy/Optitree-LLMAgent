from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


_SENTENCE_END_RE = re.compile(r"[。？！.!?]+")


@dataclass(frozen=True)
class ChunkRecord:
    index: int
    text: str
    sentence_start: int
    sentence_end: int


def _estimate_sentence_count(text: str) -> int:
    hits = len(_SENTENCE_END_RE.findall(text))
    if hits > 0:
        return hits
    return 1 if text.strip() else 0


def split_into_chunk_records(docs_context: str, delimiter: str = "\n\n") -> List[ChunkRecord]:
    parts = docs_context.split(delimiter)
    records: List[ChunkRecord] = []
    sentence_cursor = 0

    for part in parts:
        text = part.strip()
        if not text:
            continue

        sentence_count = _estimate_sentence_count(text)
        sentence_start = sentence_cursor + 1
        sentence_end = sentence_cursor + sentence_count
        sentence_cursor = sentence_end

        records.append(
            ChunkRecord(
                index=len(records),
                text=text,
                sentence_start=sentence_start,
                sentence_end=sentence_end,
            )
        )

    return records
