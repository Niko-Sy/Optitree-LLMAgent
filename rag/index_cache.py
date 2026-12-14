from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class IndexBuildPayload:
    ids: List[str]
    documents: List[str]
    embeddings: List[List[float]]
    metadatas: List[Dict[str, Any]]
    fault_count: int
    general_count: int


@dataclass(frozen=True)
class IndexHandle:
    index_key: str
    collection_name: Optional[str]
    collection: Optional[Any]
    persisted: bool
    item_count: int
    fault_count: int
    general_count: int
    payload: Optional[IndexBuildPayload]


@dataclass
class IndexCacheEntry:
    index_key: str
    collection_name: str
    created_at: float
    last_access_at: float
    ref_count: int
    item_count: int
    fault_count: int
    general_count: int
    payload: Optional[IndexBuildPayload]


class IndexCache:
    """Persistent Chroma collection cache with ref-count and TTL/LRU eviction."""

    def __init__(
        self,
        chroma_client: Any,
        max_entries: int = 20,
        ttl_seconds: int = 3600,
        collection_prefix: str = "idx_",
    ) -> None:
        self._client = chroma_client
        self._max_entries = max(1, int(max_entries))
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._collection_prefix = collection_prefix
        self._lock = threading.RLock()
        self._entries: Dict[str, IndexCacheEntry] = {}

    @staticmethod
    def derive_index_key(docs_context: str) -> str:
        digest = hashlib.sha256(docs_context.encode("utf-8")).hexdigest()
        return digest[:32]

    def get_or_build(
        self,
        docs_context: str,
        payload_builder: Callable[[], IndexBuildPayload],
        skip_dynamic_indexing: bool,
    ) -> IndexHandle:
        index_key = self.derive_index_key(docs_context)

        if skip_dynamic_indexing:
            payload = payload_builder()
            return IndexHandle(
                index_key=index_key,
                collection_name=None,
                collection=None,
                persisted=False,
                item_count=len(payload.ids),
                fault_count=payload.fault_count,
                general_count=payload.general_count,
                payload=payload,
            )

        existing = self._acquire_existing(index_key)
        if existing is not None:
            return existing

        payload = payload_builder()

        existing = self._acquire_existing(index_key)
        if existing is not None:
            return existing

        collection_name = f"{self._collection_prefix}{index_key}"
        collection = self._client.get_or_create_collection(name=collection_name)
        if payload.documents:
            # Upsert keeps this idempotent under concurrent builders.
            collection.upsert(
                ids=payload.ids,
                documents=payload.documents,
                embeddings=payload.embeddings,
                metadatas=payload.metadatas,
            )

        now = time.time()
        with self._lock:
            current = self._entries.get(index_key)
            if current is not None:
                current.ref_count += 1
                current.last_access_at = now
                return IndexHandle(
                    index_key=index_key,
                    collection_name=current.collection_name,
                    collection=collection,
                    persisted=True,
                    item_count=current.item_count,
                    fault_count=current.fault_count,
                    general_count=current.general_count,
                    payload=current.payload,
                )

            self._entries[index_key] = IndexCacheEntry(
                index_key=index_key,
                collection_name=collection_name,
                created_at=now,
                last_access_at=now,
                ref_count=1,
                item_count=len(payload.ids),
                fault_count=payload.fault_count,
                general_count=payload.general_count,
                payload=payload,
            )
            self._evict_locked(now)

        return IndexHandle(
            index_key=index_key,
            collection_name=collection_name,
            collection=collection,
            persisted=True,
            item_count=len(payload.ids),
            fault_count=payload.fault_count,
            general_count=payload.general_count,
            payload=payload,
        )

    def release(self, handle: IndexHandle) -> None:
        if not handle.persisted:
            return

        now = time.time()
        with self._lock:
            entry = self._entries.get(handle.index_key)
            if entry is None:
                return
            entry.ref_count = max(0, entry.ref_count - 1)
            entry.last_access_at = now
            self._evict_locked(now)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                key: {
                    "collection": entry.collection_name,
                    "createdAt": entry.created_at,
                    "lastAccessAt": entry.last_access_at,
                    "refCount": entry.ref_count,
                    "itemCount": entry.item_count,
                    "faultCount": entry.fault_count,
                    "generalCount": entry.general_count,
                }
                for key, entry in self._entries.items()
            }

    def _acquire_existing(self, index_key: str) -> Optional[IndexHandle]:
        now = time.time()
        with self._lock:
            entry = self._entries.get(index_key)
            if entry is None:
                return None
            entry.ref_count += 1
            entry.last_access_at = now
            collection = self._client.get_or_create_collection(name=entry.collection_name)
            return IndexHandle(
                index_key=index_key,
                collection_name=entry.collection_name,
                collection=collection,
                persisted=True,
                item_count=entry.item_count,
                fault_count=entry.fault_count,
                general_count=entry.general_count,
                payload=entry.payload,
            )

    def _evict_locked(self, now: float) -> None:
        expired_keys: List[str] = []
        for key, entry in self._entries.items():
            if entry.ref_count > 0:
                continue
            if now - entry.last_access_at >= self._ttl_seconds:
                expired_keys.append(key)

        for key in expired_keys:
            entry = self._entries.pop(key, None)
            if entry is not None:
                self._delete_collection(entry.collection_name)

        while len(self._entries) > self._max_entries:
            evictable = [entry for entry in self._entries.values() if entry.ref_count == 0]
            if not evictable:
                break
            victim = min(evictable, key=lambda item: item.last_access_at)
            self._entries.pop(victim.index_key, None)
            self._delete_collection(victim.collection_name)

    def _delete_collection(self, collection_name: str) -> None:
        try:
            self._client.delete_collection(name=collection_name)
        except Exception:
            # Collection may already be gone; best effort eviction is enough.
            return
