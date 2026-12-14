from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import chromadb
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ServiceConfig
from .harness.checkpoint import CheckpointStore
from .rag.index_cache import IndexCache


@dataclass
class GlobalResources:
    config: ServiceConfig
    tokenizer: Any
    embedding_model: SentenceTransformer
    reranker_model: CrossEncoder
    llm_model: Any
    chroma_client: chromadb.PersistentClient
    index_cache: IndexCache
    checkpoint_store: CheckpointStore


def _vram_stat_line() -> str:
    if not torch.cuda.is_available():
        return "alloc=0.00GB peak=0.00GB total=0.00GB device=cpu"

    device = torch.cuda.current_device()
    alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    return f"alloc={alloc_gb:.2f}GB peak={peak_gb:.2f}GB total={total_gb:.2f}GB device=cuda:{device}"


def _log_vram(step: str) -> None:
    print(f"[resources] {step} | {_vram_stat_line()}")


def _require_cuda_for_rag() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "RAG pipeline requires CUDA GPU, but torch.cuda.is_available() is False. "
            "Please ensure CUDA is available and visible to this process."
        )


def _force_cuda_device(device: str, role: str) -> str:
    value = str(device or "").strip().lower()
    if value.startswith("cuda"):
        return value
    print(f"[resources] warn: {role} device={device!r} overridden to 'cuda' for GPU RAG execution")
    return "cuda"


def load_resources(config: ServiceConfig) -> GlobalResources:
    _require_cuda_for_rag()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(config.model.llm_model_path, trust_remote_code=True)
    _log_vram("tokenizer_loaded")

    embedding_device = _force_cuda_device(config.embedding_device, "embedding")
    reranker_device = _force_cuda_device(config.reranker_device, "reranker")

    embedding_model = SentenceTransformer(config.model.embedding_model_path, device=embedding_device)
    _log_vram("embedding_loaded")

    reranker_model = CrossEncoder(config.model.reranker_model_path, device=reranker_device)
    _log_vram("reranker_loaded")

    llm_model = AutoModelForCausalLM.from_pretrained(
        config.model.llm_model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    ).eval()
    _log_vram("llm_loaded")

    chroma_client = chromadb.PersistentClient(path=config.chroma_persist_dir)
    _log_vram("chroma_client_ready")

    index_cache = IndexCache(
        chroma_client=chroma_client,
        max_entries=config.index_cache.max_entries,
        ttl_seconds=config.index_cache.ttl_seconds,
        collection_prefix=config.index_cache.collection_prefix,
    )
    _log_vram("index_cache_ready")

    checkpoint_store = CheckpointStore(config.checkpoint_dir)
    _log_vram("checkpoint_store_ready")

    return GlobalResources(
        config=config,
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        llm_model=llm_model,
        chroma_client=chroma_client,
        index_cache=index_cache,
        checkpoint_store=checkpoint_store,
    )


def cleanup_resources(_: GlobalResources) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
