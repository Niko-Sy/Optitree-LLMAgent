from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence


def _clamp_int(value: int, minimum: Optional[int], maximum: Optional[int]) -> int:
    result = value
    if minimum is not None and result < minimum:
        result = minimum
    if maximum is not None and result > maximum:
        result = maximum
    return result


def _clamp_float(value: float, minimum: Optional[float], maximum: Optional[float]) -> float:
    result = value
    if minimum is not None and result < minimum:
        result = minimum
    if maximum is not None and result > maximum:
        result = maximum
    return result


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    return default


def env_int(name: str, default: int, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    raw = os.getenv(name)
    if raw is None:
        return _clamp_int(default, minimum, maximum)
    try:
        value = int(raw.strip())
    except ValueError:
        value = default
    return _clamp_int(value, minimum, maximum)


def env_float(
    name: str,
    default: float,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    raw = os.getenv(name)
    if raw is None:
        return _clamp_float(default, minimum, maximum)
    try:
        value = float(raw.strip())
    except ValueError:
        value = default
    return _clamp_float(value, minimum, maximum)


def env_choice(name: str, default: str, choices: Sequence[str]) -> str:
    normalized = {item.lower(): item for item in choices}
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    return normalized.get(value, default)


def env_text(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int
    # repetition_penalty: float


@dataclass(frozen=True)
class StageGenerationConfig:
    stage1: GenerationConfig
    stage2: GenerationConfig
    stage4: GenerationConfig
    stage4_retry: GenerationConfig


@dataclass(frozen=True)
class IndexCacheConfig:
    max_entries: int
    ttl_seconds: int
    collection_prefix: str


@dataclass(frozen=True)
class ModelConfig:
    llm_model_path: str
    embedding_model_path: str
    reranker_model_path: str


@dataclass(frozen=True)
class Stage4Config:
    fault_semantic_top_k: int
    seed_context_top_k: int
    final_context_top_k: int
    periodic_cleanup_every: int
    batch_size: int               # number of fault codes to generate in one model.generate() call
    max_new_tokens_per_subtree: int  # per-subtree token budget (much smaller than global max_new_tokens)
    max_input_tokens: int         # hard cap on tokenized input length before truncation


@dataclass(frozen=True)
class AuditConfig:
    enabled: bool
    level: str
    log_prompt_text: bool
    text_max_chars: int
    list_max_items: int


@dataclass(frozen=True)
class DedupConfig:
    schema_version: str
    canonical_single_node_enabled: bool
    stage2_placeholder_lenient_match: bool
    stage1_candidate_gap_threshold: int
    stage1_rescue_enabled: bool
    stage1_rescue_max_codes: int
    stage1_rescue_context_chars: int
    stage1_rescue_fallback_enabled: bool
    stage4_foreign_code_downweight_enabled: bool
    stage4_foreign_code_penalty: float
    stage5_merge_mode: str
    and_gate_auto_downgrade_enabled: bool


@dataclass(frozen=True)
class ServiceConfig:
    model: ModelConfig
    generation: GenerationConfig
    stage_generation: StageGenerationConfig
    index_cache: IndexCacheConfig
    audit: AuditConfig
    dedup: DedupConfig
    chroma_persist_dir: str
    checkpoint_dir: str
    chunk_delimiter: str
    embedding_batch_size: int
    stage4: Stage4Config
    embedding_device: str
    reranker_device: str
    server_host: str
    server_port: int


def _decode_chunk_delimiter(raw: str) -> str:
    if raw == r"\n\n":
        return "\n\n"
    if raw == r"\n":
        return "\n"
    return raw


def load_config() -> ServiceConfig:
    llm_model_path = env_text("FAULTTREE_LLM_MODEL_PATH", "/home/zixian/project/models/Qwen3.5-35B-A3B")
    embedding_model_path = env_text("FAULTTREE_EMBEDDING_MODEL_PATH", "/home/zixian/project/model-bge-m3/bge-m3")
    reranker_model_path = env_text("FAULTTREE_RERANKER_MODEL_PATH", "/home/zixian/project/model-BGE-Reranker-v2-m3")

    # Keep run_pipeline2 sampling behavior frozen by default.
    generation = GenerationConfig(
        max_new_tokens=env_int("FAULTTREE_MAX_NEW_TOKENS", 65536, minimum=64, maximum=131072),
        do_sample=env_bool("FAULTTREE_DO_SAMPLE", True),
        temperature=env_float("FAULTTREE_TEMPERATURE", 0.5, minimum=0.0, maximum=2.0),
        top_p=env_float("FAULTTREE_TOP_P", 1.0, minimum=0.0, maximum=1.0),
        top_k=env_int("FAULTTREE_TOP_K", 40, minimum=1, maximum=512),
        # repetition_penalty=env_float("FAULTTREE_REPETITION_PENALTY", 1.0, minimum=0.0, maximum=5.0),
    )

    stage4_max_new_tokens = env_int(
        "FAULTTREE_STAGE4_MAX_NEW_TOKENS_PER_SUBTREE",
        8192,
        minimum=256,
        maximum=16384,
    )

    stage_generation = StageGenerationConfig(
        stage1=GenerationConfig(
            max_new_tokens=env_int("FAULTTREE_STAGE1_MAX_NEW_TOKENS", 16384, minimum=64, maximum=32768),
            do_sample=env_bool("FAULTTREE_STAGE1_DO_SAMPLE", False),
            temperature=env_float("FAULTTREE_STAGE1_TEMPERATURE", 0.05, minimum=0.0, maximum=2.0),
            top_p=env_float("FAULTTREE_STAGE1_TOP_P", 1.0, minimum=0.0, maximum=1.0),
            top_k=env_int("FAULTTREE_STAGE1_TOP_K", 5, minimum=1, maximum=512),
            # repetition_penalty=env_float("FAULTTREE_STAGE1_REPETITION_PENALTY", 1.05, minimum=0.0, maximum=5.0),
        ),
        stage2=GenerationConfig(
            max_new_tokens=env_int("FAULTTREE_STAGE2_MAX_NEW_TOKENS", 8192, minimum=64, maximum=32768),
            do_sample=env_bool("FAULTTREE_STAGE2_DO_SAMPLE", False),
            temperature=env_float("FAULTTREE_STAGE2_TEMPERATURE", 0.1, minimum=0.0, maximum=2.0),
            top_p=env_float("FAULTTREE_STAGE2_TOP_P", 1.0, minimum=0.0, maximum=1.0),
            top_k=env_int("FAULTTREE_STAGE2_TOP_K", 5, minimum=1, maximum=512),
            # repetition_penalty=env_float("FAULTTREE_STAGE2_REPETITION_PENALTY", 1.0, minimum=0.0, maximum=5.0),
        ),
        stage4=GenerationConfig(
            max_new_tokens=stage4_max_new_tokens,
            do_sample=env_bool("FAULTTREE_STAGE4_DO_SAMPLE", True),
            temperature=env_float("FAULTTREE_STAGE4_TEMPERATURE", 0.4, minimum=0.0, maximum=2.0),
            top_p=env_float("FAULTTREE_STAGE4_TOP_P", 0.9, minimum=0.0, maximum=1.0),
            top_k=env_int("FAULTTREE_STAGE4_TOP_K", 30, minimum=1, maximum=512),
            # repetition_penalty=env_float("FAULTTREE_STAGE4_REPETITION_PENALTY", 1.05, minimum=0.0, maximum=5.0),
        ),
        stage4_retry=GenerationConfig(
            max_new_tokens=env_int(
                "FAULTTREE_STAGE4_RETRY_MAX_NEW_TOKENS_PER_SUBTREE",
                stage4_max_new_tokens,
                minimum=256,
                maximum=16384,
            ),
            do_sample=env_bool("FAULTTREE_STAGE4_RETRY_DO_SAMPLE", False),
            temperature=env_float("FAULTTREE_STAGE4_RETRY_TEMPERATURE", 0.1, minimum=0.0, maximum=2.0),
            top_p=env_float("FAULTTREE_STAGE4_RETRY_TOP_P", 1.0, minimum=0.0, maximum=1.0),
            top_k=env_int("FAULTTREE_STAGE4_RETRY_TOP_K", 5, minimum=1, maximum=512),
            # repetition_penalty=env_float(
            #     "FAULTTREE_STAGE4_RETRY_REPETITION_PENALTY",
            #     1.0,
            #     minimum=0.0,
            #     maximum=5.0,
            # ),
        ),
    )

    index_cache = IndexCacheConfig(
        max_entries=env_int("FAULTTREE_INDEX_CACHE_MAX_ENTRIES", 20, minimum=1, maximum=500),
        ttl_seconds=env_int("FAULTTREE_INDEX_CACHE_TTL_SECONDS", 3600, minimum=30, maximum=604800),
        collection_prefix=env_text("FAULTTREE_INDEX_COLLECTION_PREFIX", "idx_"),
    )

    audit = AuditConfig(
        enabled=env_bool("FAULTTREE_AUDIT_ENABLED", True),
        level=env_choice("FAULTTREE_AUDIT_LEVEL", "info", ["debug", "info", "warn", "error"]),
        log_prompt_text=env_bool("FAULTTREE_AUDIT_LOG_PROMPT_TEXT", False),
        text_max_chars=env_int("FAULTTREE_AUDIT_TEXT_MAX_CHARS", 1500, minimum=128, maximum=20000),
        list_max_items=env_int("FAULTTREE_AUDIT_LIST_MAX_ITEMS", 200, minimum=1, maximum=5000),
    )

    dedup = DedupConfig(
        schema_version=env_text("FAULTTREE_DEDUP_SCHEMA_VERSION", "v1"),
        canonical_single_node_enabled=env_bool("FAULTTREE_CANONICAL_SINGLE_NODE_ENABLED", True),
        stage2_placeholder_lenient_match=env_bool("FAULTTREE_STAGE2_PLACEHOLDER_LENIENT_MATCH", True),
        stage1_candidate_gap_threshold=env_int(
            "FAULTTREE_STAGE1_CANDIDATE_GAP_THRESHOLD",
            5,
            minimum=0,
            maximum=1000,
        ),
        stage1_rescue_enabled=env_bool("FAULTTREE_STAGE1_RESCUE_ENABLED", True),
        stage1_rescue_max_codes=env_int("FAULTTREE_STAGE1_RESCUE_MAX_CODES", 30, minimum=1, maximum=1000),
        stage1_rescue_context_chars=env_int(
            "FAULTTREE_STAGE1_RESCUE_CONTEXT_CHARS",
            1600,
            minimum=200,
            maximum=20000,
        ),
        stage1_rescue_fallback_enabled=env_bool("FAULTTREE_STAGE1_RESCUE_FALLBACK_ENABLED", True),
        stage4_foreign_code_downweight_enabled=env_bool("FAULTTREE_STAGE4_FOREIGN_CODE_DOWNWEIGHT_ENABLED", True),
        stage4_foreign_code_penalty=env_float(
            "FAULTTREE_STAGE4_FOREIGN_CODE_PENALTY",
            0.35,
            minimum=0.0,
            maximum=5.0,
        ),
        stage5_merge_mode=env_choice(
            "FAULTTREE_STAGE5_MERGE_MODE",
            "normalize_merge",
            ["normalize_merge", "detect_only"],
        ),
        and_gate_auto_downgrade_enabled=env_bool("FAULTTREE_AND_GATE_AUTO_DOWNGRADE_ENABLED", True),
    )

    return ServiceConfig(
        model=ModelConfig(
            llm_model_path=llm_model_path,
            embedding_model_path=embedding_model_path,
            reranker_model_path=reranker_model_path,
        ),
        generation=generation,
        stage_generation=stage_generation,
        index_cache=index_cache,
        audit=audit,
        dedup=dedup,
        chroma_persist_dir=env_text("FAULTTREE_CHROMA_PERSIST_DIR", "./fta_vector_db"),
        checkpoint_dir=env_text("FAULTTREE_CHECKPOINT_DIR", "./checkpoints"),
        chunk_delimiter=_decode_chunk_delimiter(env_text("FAULTTREE_CHUNK_DELIMITER", r"\n\n")),
        embedding_batch_size=env_int("FAULTTREE_EMBEDDING_BATCH_SIZE", 256, minimum=1, maximum=1024),
        stage4=Stage4Config(
            fault_semantic_top_k=env_int("FAULTTREE_STAGE4_FAULT_SEMANTIC_TOP_K", 8, minimum=1, maximum=100),
            seed_context_top_k=env_int("FAULTTREE_STAGE4_SEED_CONTEXT_TOP_K", 6, minimum=1, maximum=100),
            final_context_top_k=env_int("FAULTTREE_STAGE4_FINAL_CONTEXT_TOP_K", 10, minimum=1, maximum=100),
            periodic_cleanup_every=env_int("FAULTTREE_STAGE4_PERIODIC_CLEANUP_EVERY", 5, minimum=1, maximum=100),
            batch_size=env_int("FAULTTREE_STAGE4_BATCH_SIZE", 15, minimum=1, maximum=32),
            max_new_tokens_per_subtree=stage4_max_new_tokens,
            max_input_tokens=env_int(
                "FAULTTREE_STAGE4_MAX_INPUT_TOKENS", 32768, minimum=1024, maximum=32768
            ),
        ),
        embedding_device=env_choice("FAULTTREE_EMBEDDING_DEVICE", "cuda", ["cpu", "cuda"]),
        reranker_device=env_choice("FAULTTREE_RERANKER_DEVICE", "cuda", ["cpu", "cuda"]),
        server_host=env_text("FAULTTREE_SERVER_HOST", "0.0.0.0"),
        server_port=env_int("FAULTTREE_SERVER_PORT", 8001, minimum=1, maximum=65535),
    )
