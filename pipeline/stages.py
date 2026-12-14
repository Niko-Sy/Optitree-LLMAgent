from __future__ import annotations

import copy
import re
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from ..audit import emit_audit_event, summarize_list
from ..config import GenerationConfig
from ..contracts import FaultTreeConfigModel, FaultTreeRequest
from ..harness.json_harness import parse_json_with_fallbacks, run_json_harness
from ..harness.stage_harness import run_stage_with_retry, stage_boundary_cleanup
from ..rag.chunker import ChunkRecord, split_into_chunk_records
from ..rag.embedder import build_embeddings
from ..rag.index_cache import IndexBuildPayload, IndexHandle
from ..rag.retriever import (
    classify_chunk_records,
    dedupe_chunk_records,
    exact_match_chunks,
    expand_with_neighbors,
    extract_seed_queries,
)
from ..resources import GlobalResources



def _build_stage4_system_prompt(code: str) -> str:
    return f"""Role: 你是一名资深可靠性分析专家，擅长工业故障树（FTA）分析。
Task: 深入解析输入的故障描述，结合组件定义与参数规则，提取标准且严谨的 JSON 格式故障树。

你当前正在处理的【唯一目标故障码】是：>>> {code} <<<
检索到的 Context 文本中由于截断原因，必然包含了大量其他相邻故障码（如 F01003, F01014 等）的信息。
你必须只锁定与【{code}】直接相关的现象、原因和处理措施！
严禁提取任何与【{code}】无关的处理段落！如果强行缝合，将导致极度危险的工业误操作！

【节点数据结构 严格遵守】:
你必须根据节点类型，严格应用以下两套不同的 JSON 字典结构！绝对不允许混杂或多出任何额外字段！

>>> 结构 A：根节点与中间节点 (顶事件与中间层) <<<
必须且仅包含以下 4 个字段（严禁出现 treatment 和 evidence 字段！）：
1. "label" (string): 节点名称。根节点格式必须为“[故障码] [简要描述]”。中间节点仅输出“[简要描述]”。
2. "type" (string): 必须为 "Intermediate Events"。
3. "logic_gate" (string): 必须根据常识填入 "OR" 或 "AND"。
4. "children" (array): 包含下一层级子节点对象的数组。

>>> 结构 B：底事件 (叶子节点) <<<
必须且仅包含以下 6 个字段：
1. "label" (string): 仅输出“[简要描述]”（严禁携带故障码）。
2. "type" (string): 必须为 "Basic Events"。
3. "logic_gate" (string): 必须为绝对的空字符串 ""。
4. "children" (array): 必须为绝对的空数组 []。
5. "treatment" (string): 根据原文提取的完整维修建议或处理措施。必须包含所有排查步骤、复位操作、替换指令及具体参数，严禁遗漏细节！
6. "evidence" (string): 原创溯源证据（字符串格式）。必须尽最大可能包含该故障现象/条件的原句。
   **【Evidence 提取铁律】**：必须是从输入文本中原样提取的、完整的连续字符串（字对字完全一致）！严禁概括、改写或擅自截断！


【Constraints】:
- 输出结果必须是一个且仅包含一个合法的 JSON 对象（字典格式）。
- 最终输出必须是纯粹的 JSON 字符串格式，严禁包含任何前言、后语、解释性文字，严禁使用 ```json 等 Markdown 代码块标记包裹。"""

def _build_extra_constraints(max_depth: int, max_children: int) -> str:
    """Build the Stage4 output constraint string from config-derived limits.

    Mapping convention (maintains backward-compatible defaults):
      max_depth   = config.depth * 2   (default 4 → 8, matching old hardcoded value)
      max_children = min(config.maxNodes, 20)  (default 30 → capped at 20)
    """
    return (
        f"输出约束：①每棵子树深度不超过{max_depth}层；"
        f"②每个中间节点子节点数量不超过{max_children}个；"
        "③evidence 必须完全使用原文内容片段，不得做任何改动，包括标点符号和空格也不能改动；"
        "④逻辑门选择规则：只有当原文明确表示多个子条件必须同时成立时才使用 AND；"
        "若任一原因即可触发上层故障，或文本仅表达排查顺序/处理步骤（先、再、然后等），必须使用 OR。"
    )

_STAGE4_SELF_CHECK = (
        "生成完成后请在输出前验证："
        "①所有叶子节点 type 为 'Basic Events'；"
        "②所有 Basic Events 的 evidence 字段非空且符合格式。"
)

def _build_stage1_system_prompt(top_event: str, user_requirement: str, filename: str) -> str:
    """Stage1 prompt for single-pass extraction in run_pipeline2."""
    return f"""Role: 你是一位资深的工业自动化与可靠性分析专家，负责为故障树分析提取底层逻辑数据。

Target Top Event: {top_event} {user_requirement}

Task: 仔细阅读提供的技术文档，精准提取原文中出现的所有故障码及相关信息。
注意：当前提供的文档本身就是《{filename}》，因此文档中出现的【所有】故障代码均默认与该故障直接相关，除非用户在特定要求中明确排除了某些类型，或者并非要求提供以该故障作为顶事件。

【提取铁律 绝对服从】:
1. 故障码精准度 (防篡改):
   - 必须【字对字】原样提取原文中的故障码，严禁任何形式的改写或“自动纠错”！
   - 严禁修改首字母前缀！原文如果是 A01006，绝对不允许写成 F01006。
2. 模块层级归属 (就近锚定):
   - 模块名称（module）必须严格对应原文中该故障码所属的最新层级标题。
   - 严禁跨章节归类，必须直接照抄原文的标题文本（去除章节号）。
3. 【反惰性防漏规则】 (CRITICAL):
   - 你必须像扫描仪一样从头到尾逐行读取文本。
   - 只要原文出现了以“故障代码”四个字开头的段落，就必须毫无遗漏地将其提取出来！
   - 严禁因为故障类型看似轻微（如单位转换、参数修改）而将其忽略。
   - 不要偷工减料，不要使用省略号代表后续故障。必须输出完整的数组。

Hierarchy Logic:
第一层 (Root): 固定为 "{top_event}"
第二层 (Module): 严格从文档章节标题提取故障所属模块。
第三层 (Fault): 故障码与描述（如：F01000驱动系统故障）。   

【Output Format (Strict JSON)】:
必须输出一个合法的 JSON 对象，包含一个 `faults` 数组。严禁包含任何前言、后语、解释性文字或 markdown 标签：
[
  {{
    "faultCode": "故障代码（如：F01000，F01611（A），...）"（文档为中文括号则用中文括号，文档是英文括号则用英文括号）,
    "fault": "故障（格式为故障码+简要故障描述，如：F01000驱动系统故障，F01611（A）监控通道故障，...）",
    "module": "所属模块名称",
    "root": "{top_event}"
  }}
]"""

# def _build_stage1_system_prompt(root: str) -> str:
#     """Stage1 prompt for single-pass extraction in run_pipeline2."""
#     return """Role: 你是一位工业自动化专家，负责将故障码精确归类到硬件架构中。

# Task: 请阅读文档，严格依据文档的章节对故障码进行架构分类。

# Hierarchy Logic:
# 第一层 (Root): 统一为文档中的顶层系统故障
# 第二层 (Module): 严格且**只能**从当前故障在文档中所处的“章节标题”中提取Module名称，将故障按单元或模块划分
# 第三层 (Fault): 故障（请包含故障码与简要的故障描述，内容必须从文档中直接提取，格式如：F01000驱动系统故障，F01611（A）监控通道故障，...）


# Output Format (Strict):
# 请仅输出 JSON 格式的对象数组，严禁输出任何开场白、解释或结论，开头禁止有```json```指明使用json语言，需直接输出故障树。格式如下：
# [
#     {{
#     "faultCode": "故障代码（如：F01000，F01611（A），...）",
#     "fault": "故障（格式为故障码+简要故障描述，如：F01000驱动系统故障，F01611（A）监控通道故障，...）",
#     "module": "所属模块名称",
#     "root": "统一为文档中的顶层系统故障"
#     }}
# ]"""


def _build_stage2_system_prompt(top_event: str) -> str:
    # root_text = str(top_event or "").strip() or "系统故障(root)"
    prompt = f"""你是专业的JSON格式转换专家。请将输入的故障码数组转换成标准的故障树结构。
请严格按照我的要求，把输入的【原始故障树JSON数组】转换成我指定的【目标标准JSON结构】，不要添加任何解释，只输出最终JSON，不能有多余文字、注释、换行。

====================
【原始数据说明】
原始数据是多条独立的故障树JSON，每条对应一个故障码。
每条包含：label（故障名称）、type、logic_gate、children、treatment、evidence 等字段。

====================
【目标输出格式 严格遵守】
{{
    "label": "{top_event}",
    "type": "Top Event",
    "logic_gate": "OR",
    "children": [
        {{
            "label": "故障单元或模块(module)",
            "type": "Intermediate Events",
            "logic_gate": "OR",
            "children": ["故障代码（如：F01000，F01611（A），...）", ...]
        }},
        ...多条故障依次放在children里...
    ]
}}


【提取规则】
1. label 从fault中提取，保持原始完整内容不变
2. 最外层根节点固定为："{top_event}"。
4. 把所有输入的，属于相同moduel的多条故障合并到同一个 children 数组中
5. 输出必须是合法JSON，不能有多余文字、注释、换行错误
6. 所有子节点 children 完整保留，不修改结构
====================
"""
    return prompt



_BUCKET_FAULT = "fault_codes_db"
_BUCKET_GENERAL = "general_context_db"

@dataclass(frozen=True)
class FaultCodeItem:
    fault_code: str
    fault: str
    module: str
    root: str


@dataclass(frozen=True)
class Stage1Result:
    fault_items: List[FaultCodeItem]
    fault_code_list: List[str]
    fault_list: List[str]
    module_to_faults: Dict[str, List[str]]
    module_to_codes: Dict[str, List[str]]
    code_to_modules: Dict[str, List[str]]
    code_to_fault: Dict[str, str]
    canonical_code_to_fault: Dict[str, str]
    top_event: str
    candidate_code_count: int
    candidate_minus_final_count: int
    candidate_gap_count: int
    rescue_attempted_count: int
    rescue_added_count: int
    rescue_fallback_added_count: int
    source_path: str
    model_analysis: Dict[str, Any]


@dataclass(frozen=True)
class Stage2Result:
    skeleton_tree: Dict[str, Any]
    placeholder_warnings: List[str]
    model_analysis: Dict[str, Any]


@dataclass(frozen=True)
class Stage3Result:
    index_handle: IndexHandle
    chunk_records: List[ChunkRecord]
    fault_chunks: List[ChunkRecord]
    general_chunks: List[ChunkRecord]
    chunk_count: int
    fault_chunk_count: int
    general_chunk_count: int
    from_cache: bool


@dataclass(frozen=True)
class Stage4CodeResult:
    code: str
    fault: str
    tree: Dict[str, Any]
    status: str
    error: str
    from_checkpoint: bool


@dataclass(frozen=True)
class Stage4Result:
    checkpoint_key: str
    results: List[Stage4CodeResult]
    ok_count: int
    failed_count: int
    checkpoint_hit_count: int


def _fault_item_to_dict(item: FaultCodeItem) -> Dict[str, str]:
    return {
        "faultCode": str(item.fault_code or ""),
        "fault": str(item.fault or ""),
        "module": str(item.module or ""),
        "root": str(item.root or ""),
    }


def _build_fault_text(code: str, raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return f"{code}故障"
    if code and code in text:
        return text
    if code:
        return f"{code}{text}"
    return text


def _build_fault_item_from_text(
    text: str,
    default_module: str,
    default_root: str,
    fallback_code: str = "",
) -> Optional[FaultCodeItem]:
    raw_text = str(text or "").strip()
    fault_code = str(fallback_code or "").strip()
    if not fault_code:
        return None
    return FaultCodeItem(
        fault_code=fault_code,
        fault=_build_fault_text(fault_code, raw_text),
        module=default_module,
        root=default_root,
    )


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _normalize_code_token(value: str) -> str:
    text = _normalize_text(value)
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("，", ",").replace("、", ",")
    return text.upper()


def _extract_foreign_codes_from_text(text: str, current_code: str, known_codes: Sequence[str]) -> List[str]:
    """Find known fault codes (other than current_code) that appear in text."""
    current_norm = _normalize_code_token(current_code)
    text_norm = _normalize_text(text).upper()
    seen: Set[str] = set()
    foreign: List[str] = []
    for code in known_codes:
        norm = _normalize_code_token(code)
        if norm and norm != current_norm and norm not in seen and norm in text_norm:
            foreign.append(norm)
            seen.add(norm)
    return sorted(foreign)


def _rerank_records_with_foreign_penalty(
    resources: GlobalResources,
    query: str,
    records: List[ChunkRecord],
    top_k: int,
    current_code: str,
    known_fault_codes: Sequence[str],
) -> Tuple[List[ChunkRecord], Dict[str, Any]]:
    if not records:
        return [], {
            "penalizedChunkCount": 0,
            "foreignCodeCount": 0,
            "topForeignCodes": [],
        }

    pairs = [(query, record.text) for record in records]
    scores = resources.reranker_model.predict(pairs)

    downweight_enabled = bool(resources.config.dedup.stage4_foreign_code_downweight_enabled)
    penalty = float(resources.config.dedup.stage4_foreign_code_penalty)

    scored_rows: List[Tuple[float, ChunkRecord, List[str]]] = []
    penalized_chunk_count = 0
    foreign_counter: Counter[str] = Counter()

    for record, raw_score in zip(records, scores):
        foreign_codes = _extract_foreign_codes_from_text(record.text, current_code, known_fault_codes)
        adjusted_score = float(raw_score)
        if foreign_codes and downweight_enabled and penalty > 0:
            # Cap at 2 to prevent comprehensive multi-code chunks from being
            # over-penalised; such chunks often contain the richest context.
            adjusted_score -= penalty * float(min(len(foreign_codes), 2))
            penalized_chunk_count += 1

        for code in foreign_codes:
            foreign_counter[code] += 1

        scored_rows.append((adjusted_score, record, foreign_codes))

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    top_rows = scored_rows[: max(1, top_k)]
    top_records = [record for _, record, _ in top_rows]

    top_foreign_codes = [
        {"code": code, "hits": hits}
        for code, hits in foreign_counter.most_common(10)
    ]
    profile = {
        "penalizedChunkCount": penalized_chunk_count,
        "foreignCodeCount": len(foreign_counter),
        "topForeignCodes": top_foreign_codes,
    }
    return top_records, profile


def _anchor_subtree_top_label(subtree: Dict[str, Any], canonical_label: str, fallback_code: str) -> Dict[str, Any]:
    anchored = copy.deepcopy(subtree)

    def _normalize_evidence(node: Any) -> Any:
        if isinstance(node, dict):
            normalized: Dict[str, Any] = {}
            for key, value in node.items():
                if key == "evidence" and isinstance(value, list):
                    normalized[key] = "\n".join(
                        str(item).strip()
                        for item in value
                        if str(item).strip()
                    )
                else:
                    normalized[key] = _normalize_evidence(value)
            return normalized
        if isinstance(node, list):
            return [_normalize_evidence(item) for item in node]
        return node

    anchored = _normalize_evidence(anchored)
    canonical = str(canonical_label or "").strip()
    if not canonical:
        canonical = str(fallback_code or "").strip() or str(anchored.get("label") or "UNKNOWN")

    anchored["label"] = canonical
    anchored["type"] = "Intermediate Events"
    anchored.setdefault("logic_gate", "OR")
    if not isinstance(anchored.get("children"), list):
        anchored["children"] = []
    anchored.setdefault("treatment", "")
    anchored.setdefault("evidence", "")
    anchored["_normalized_code"] = _normalize_code_token(fallback_code)
    anchored["_is_reference"] = False
    anchored["_reference_code"] = ""
    return anchored




#     return f"""你是一名工业故障诊断专家。

# 任务：从文档中只提取顶事件为“{root}”的故障树相关故障码及其所属模块。

# 抽取规则：
# 1. 只保留属于顶事件“{root}”的内容。
# 2. 如果文档中存在多个系统、多个故障树或多个顶事件，忽略与“{root}”无关的内容。
# 3. root 字段固定为“{root}”。
# 4. module 必须且只能取自该故障码所在位置对应的章节标题、模块标题或单元标题，不允许改写、概括或自拟。
# 5. faultCode 只输出故障代码本身，如：F01000、F01611（A）。
# 6. fault 必须输出“故障码+简要故障描述”，且内容必须直接来自文档原文。
# 7. 若无法明确判断某故障码属于“{root}”，则不要输出。
# 8. 严禁编造文档中不存在的故障码、模块名或故障描述。
# 9. 同一故障码只输出一次。

# 只允许输出 JSON 数组，不允许输出任何解释、标题、前后缀、Markdown、代码块标记。

# 输出格式：
# [
#   {{
#     "faultCode": "F01000",
#     "fault": "F01000驱动系统故障",
#     "module": "模块名称",
#     "root": "{root}"
#   }}
# ]
# """


def _llm_generate(
    resources: GlobalResources,
    user_input: str,
    system_prompt: str,
    *,
    generation_config: Optional[GenerationConfig] = None,
    temperature: Optional[float] = None,
    do_sample: Optional[bool] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    # repetition_penalty: Optional[float] = None,
    max_new_tokens: Optional[int] = None,
) -> str:
    tokenizer = resources.tokenizer
    model = resources.llm_model
    generation = generation_config or resources.config.generation

    eff_temperature = temperature if temperature is not None else generation.temperature
    eff_do_sample = do_sample if do_sample is not None else generation.do_sample
    eff_top_p = top_p if top_p is not None else generation.top_p
    eff_top_k = top_k if top_k is not None else generation.top_k
    # eff_repetition_penalty = (
    #     repetition_penalty if repetition_penalty is not None else generation.repetition_penalty
    # )
    eff_max_new_tokens = max_new_tokens if max_new_tokens is not None else generation.max_new_tokens

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=eff_max_new_tokens,
            do_sample=eff_do_sample,
            temperature=eff_temperature,
            top_p=eff_top_p,
            top_k=eff_top_k,
            # repetition_penalty=eff_repetition_penalty,
        )

    new_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]

    del model_inputs, generated_ids, new_ids
    return response


def _embed_query_vector(resources: GlobalResources, query_text: str) -> List[float]:
    encoded = resources.embedding_model.encode(
        [query_text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return encoded[0].tolist()


def _query_records_from_payload(
    index_handle: IndexHandle,
    query_vector: List[float],
    bucket: str,
    top_k: int,
    by_index: Dict[int, ChunkRecord],
    resources: GlobalResources,
) -> List[ChunkRecord]:
    payload = index_handle.payload
    if payload is None:
        return []

    candidate_records: List[ChunkRecord] = []
    candidate_embeddings: List[List[float]] = []
    for metadata, embedding in zip(payload.metadatas, payload.embeddings):
        if str(metadata.get("bucket", "")) != bucket:
            continue
        try:
            chunk_index = int(metadata.get("chunk_index", -1))
        except (TypeError, ValueError):
            continue
        record = by_index.get(chunk_index)
        if record is None:
            continue
        candidate_records.append(record)
        candidate_embeddings.append(embedding)

    if not candidate_records:
        return []

    compute_device = "cuda"

    query_tensor = torch.as_tensor(query_vector, dtype=torch.float32, device=compute_device)
    embedding_tensor = torch.as_tensor(candidate_embeddings, dtype=torch.float32, device=compute_device)
    scores = torch.matmul(embedding_tensor, query_tensor)

    k = min(max(1, top_k), int(scores.shape[0]))
    top_indices = torch.topk(scores, k=k, largest=True).indices.detach().cpu().tolist()

    del query_tensor, embedding_tensor, scores
    return [candidate_records[idx] for idx in top_indices]


def _query_records_from_collection(
    index_handle: IndexHandle,
    query_vector: List[float],
    bucket: str,
    top_k: int,
    by_index: Dict[int, ChunkRecord],
) -> List[ChunkRecord]:
    collection = index_handle.collection
    if collection is None:
        return []

    response = collection.query(
        query_embeddings=[query_vector],
        n_results=max(1, top_k),
        where={"bucket": bucket},
        include=["metadatas", "documents"],
    )

    records: List[ChunkRecord] = []
    metadatas = response.get("metadatas") or []
    if not metadatas:
        return records

    for metadata in metadatas[0]:
        if not isinstance(metadata, dict):
            continue
        try:
            chunk_index = int(metadata.get("chunk_index", -1))
        except (TypeError, ValueError):
            continue
        record = by_index.get(chunk_index)
        if record is not None:
            records.append(record)

    return dedupe_chunk_records(records)


def _semantic_retrieve(
    query_text: str,
    bucket: str,
    top_k: int,
    stage3: Stage3Result,
    resources: GlobalResources,
) -> List[ChunkRecord]:
    query = str(query_text or "").strip()
    if not query:
        return []

    by_index = {record.index: record for record in stage3.chunk_records}
    query_vector = _embed_query_vector(resources, query)

    if stage3.index_handle.payload is not None:
        return _query_records_from_payload(
            stage3.index_handle,
            query_vector,
            bucket,
            top_k,
            by_index,
            resources,
        )

    return _query_records_from_collection(stage3.index_handle, query_vector, bucket, top_k, by_index)


# def _rerank_records(
#     resources: GlobalResources,
#     query: str,
#     records: List[ChunkRecord],
#     top_k: int,
# ) -> List[ChunkRecord]:
#     if not records:
#         return []

#     pairs = [(query, record.text) for record in records]
#     scores = resources.reranker_model.predict(pairs)
#     ranked = sorted(zip(records, scores), key=lambda item: item[1], reverse=True)
#     return [record for record, _ in ranked[: max(1, top_k)]]


# def _render_chunk_context(records: List[ChunkRecord]) -> str:
#     if not records:
#         return ""
#     lines = [
#         f"[chunk:{record.index}|sent:{record.sentence_start}-{record.sentence_end}] {record.text}"
#         for record in records
#     ]
#     return "\n".join(lines)


def _build_stage4_user_prompt(
    query: str,
    fault_chunks: List[ChunkRecord],
    context_chunks: List[ChunkRecord],
    max_depth: int = 8,
    max_children: int = 20,
) -> str:
    _ = (max_depth, max_children)
    prompt = f"请严格聚焦并深度解析【{query}】的故障。\n"
    prompt += "【排他性警告 (CRITICAL)】：\n"
    prompt += "以下提供的 Input 和 Context 是系统粗略检索出的片段，其中必然混杂了大量【其他无关故障码】的信息。\n"
    prompt += f"你必须充当一个严格的过滤器，只提取和【{query}】存在直接逻辑或物理关联的内容。\n"
    prompt += "绝对禁止将其他故障码的现象、原因或维修建议混入最终结果中！张冠李戴将导致严重的工业安全事故！如果原文对于某个底事件确实没有给出处理建议，请严格输出“未提及”，绝不能从其他故障处生搬硬套！\n\n"
    prompt += "Input (检索到的主要数据):\n"
    if fault_chunks:
        for i, chunk in enumerate(fault_chunks):
            prompt += f"{i+1}. {chunk.text}\n"
    else:
        prompt += "暂无直接匹配的故障数据。\n"

    prompt += "\nContext (背景知识与参数说明):\n"
    if context_chunks:
        for i, chunk in enumerate(context_chunks):
            prompt += f"{i+1}. {chunk.text}\n"
    return prompt


def _build_stage4_minimal_retry_prompt(
    fault: str,
    max_depth: int = 8,
    max_children: int = 20,
) -> str:
    """Compact prompt for JSON-parse retries: omits bulky RAG context to avoid
    exceeding the effective context window on the second attempt."""
    lines = [
        f"请解析{fault}的故障",
        "",
        _build_extra_constraints(max_depth, max_children),
        _STAGE4_SELF_CHECK,
    ]
    return "\n".join(lines)


def _build_placeholder_leaf(code: str, error: str) -> Dict[str, Any]:
    reason = str(error or "unknown error")
    return {
        "label": code,
        "type": "Basic Events",
        "logic_gate": "",
        "children": [],
        "treatment": "解析失败，无法提取维修建议",
        "evidence": f"解析失败，无法提取维修建议: {reason}",
    }


@dataclass(frozen=True)
class _Stage4PromptBundle:
    """All retrieval results and prompts for a single fault code, pre-computed before LLM calls."""
    item: FaultCodeItem
    canonical_fault_label: str
    system_prompt: str
    user_prompt: str


def _retrieve_stage4_prompt(
    item: FaultCodeItem,
    stage3: Stage3Result,
    resources: GlobalResources,
    known_fault_codes: Sequence[str],
    canonical_fault_label: str,
    trace_id: str = "",
    user_config: Optional[FaultTreeConfigModel] = None,
) -> _Stage4PromptBundle:
    """Phase-A of Stage4: RAG retrieval and prompt construction (no LLM call).

    Separating retrieval from generation allows all prompts to be pre-built so
    that LLM calls can be issued in one batched model.generate() invocation.
    """
    exact_hits = exact_match_chunks(item.fault_code, stage3.chunk_records)
    if exact_hits:
        fault_chunks = expand_with_neighbors(exact_hits, stage3.chunk_records)
    else:
        fault_chunks = []

    if not fault_chunks:
        fault_chunks = _semantic_retrieve(
            query_text=item.fault,
            bucket=_BUCKET_FAULT,
            top_k=resources.config.stage4.fault_semantic_top_k,
            stage3=stage3,
            resources=resources,
        )

    fault_chunks, fault_pollution_profile = _rerank_records_with_foreign_penalty(
        resources=resources,
        query=item.fault_code,
        records=fault_chunks,
        top_k=resources.config.stage4.fault_semantic_top_k,
        current_code=item.fault_code,
        known_fault_codes=known_fault_codes,
    )

    seed_queries = extract_seed_queries(fault_chunks)
    # Fallback: if keyword seeds are empty, use the fault description itself
    if not seed_queries:
        seed_queries = [item.fault]

    context_candidates: List[ChunkRecord] = []
    for seed in seed_queries:
        context_candidates.extend(
            _semantic_retrieve(
                query_text=seed,
                bucket=_BUCKET_GENERAL,
                top_k=resources.config.stage4.seed_context_top_k,
                stage3=stage3,
                resources=resources,
            )
        )
    context_candidates = dedupe_chunk_records(context_candidates)

    ranked_context, context_pollution_profile = _rerank_records_with_foreign_penalty(
        resources=resources,
        query=item.fault_code,
        records=context_candidates,
        top_k=resources.config.stage4.final_context_top_k,
        current_code=item.fault_code,
        known_fault_codes=known_fault_codes,
    )

    _ = user_config or FaultTreeConfigModel()
    user_prompt = _build_stage4_user_prompt(item.fault, fault_chunks, ranked_context)
    system_prompt = _build_stage4_system_prompt(item.fault_code)

    emit_audit_event(
        resources.config,
        trace_id,
        "stage4_serial_rag",
        "subtree_retrieval_profile",
        code=item.fault_code,
        exactHitCount=len(exact_hits),
        faultChunkCount=len(fault_chunks),
        contextChunkCount=len(ranked_context),
        faultPenalizedChunkCount=fault_pollution_profile["penalizedChunkCount"],
        contextPenalizedChunkCount=context_pollution_profile["penalizedChunkCount"],
        faultForeignCodeCount=fault_pollution_profile["foreignCodeCount"],
        contextForeignCodeCount=context_pollution_profile["foreignCodeCount"],
        topFaultForeignCodes=summarize_list(resources.config, fault_pollution_profile["topForeignCodes"]),
        topContextForeignCodes=summarize_list(resources.config, context_pollution_profile["topForeignCodes"]),
    )

    return _Stage4PromptBundle(
        item=item,
        canonical_fault_label=canonical_fault_label,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


def _batch_llm_generate(
    resources: GlobalResources,
    prompts: List[str],
    system_prompts: List[str],
    generation_config: Optional[GenerationConfig] = None,
) -> List[str]:
    """Run N prompts through the LLM in one batched model.generate() call.

    Uses left-padding so every sequence in the batch ends at the same position
    before the first generated token, which is required for decoder-only models.
    The ``max_new_tokens_per_subtree`` config cap (default 4096) is used instead
    of the global ``max_new_tokens`` (65536) to keep KV-cache usage proportional
    to actual subtree size.
    """
    tokenizer = resources.tokenizer
    model = resources.llm_model
    generation = generation_config or resources.config.generation
    stage4_cfg = resources.config.stage4

    if len(prompts) != len(system_prompts):
        raise ValueError("batch prompt count must equal system prompt count")

    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt, system_prompt in zip(prompts, system_prompts)
    ]

    # Decoder-only models require left-padding for batched generation so that
    # the generated tokens always start at the same column index across all rows.
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
            tokenizer.pad_token_id = pad_id

        model_inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=stage4_cfg.max_input_tokens,
        ).to(model.device)
    finally:
        tokenizer.padding_side = original_padding_side

    input_seq_len = model_inputs.input_ids.shape[1]
    eff_max_new_tokens = min(stage4_cfg.max_new_tokens_per_subtree, generation.max_new_tokens)

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=eff_max_new_tokens,
            do_sample=generation.do_sample,
            temperature=generation.temperature,
            top_p=generation.top_p,
            top_k=generation.top_k,
            # repetition_penalty=generation.repetition_penalty,
            pad_token_id=pad_id,
        )

    responses: List[str] = []
    for i in range(len(prompts)):
        # After left-padding, input tokens occupy columns [0, input_seq_len).
        # Generated tokens occupy columns [input_seq_len, ...).
        new_ids = generated_ids[i, input_seq_len:]
        responses.append(tokenizer.decode(new_ids, skip_special_tokens=True))

    del model_inputs, generated_ids
    return responses


def _build_stage4_subtree_from_bundle(
    bundle: _Stage4PromptBundle,
    resources: GlobalResources,
    trace_id: str,
) -> Dict[str, Any]:
    """Phase-B individual (single-item) fallback: used when batch generation fails or
    produces unparseable JSON for a specific fault code.

    All retries reuse the exact same user/system prompt text (run_pipeline2 parity).
    """
    stage4_generation = resources.config.stage_generation.stage4
    stage4_retry_generation = resources.config.stage_generation.stage4_retry

    def _run_stage4_harness_once() -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        max_attempts = 3

        for attempt in range(max_attempts):
            profile = stage4_generation if attempt == 0 else stage4_retry_generation
            raw = _llm_generate(
                resources,
                bundle.user_prompt,
                bundle.system_prompt,
                generation_config=profile,
            )

            try:
                parsed = parse_json_with_fallbacks(raw)
            except Exception as exc:
                last_error = exc
                emit_audit_event(
                    resources.config,
                    trace_id,
                    f"stage4_json_harness_{bundle.item.fault_code}",
                    "json_parse_retry_same_prompt",
                    level="warn",
                    attempt=attempt + 1,
                    maxAttempts=max_attempts,
                    errorType=type(exc).__name__,
                    error=str(exc),
                )
                continue

            if isinstance(parsed, dict):
                return parsed

            last_error = ValueError(f"stage4 subtree output must be dict, got {type(parsed).__name__}")
            emit_audit_event(
                resources.config,
                trace_id,
                f"stage4_json_harness_{bundle.item.fault_code}",
                "json_type_retry_same_prompt",
                level="warn",
                attempt=attempt + 1,
                maxAttempts=max_attempts,
                parsedType=type(parsed).__name__,
            )

        if last_error is None:
            raise ValueError("stage4 generation exhausted without output")
        raise ValueError(str(last_error)) from last_error

    subtree = run_stage_with_retry(
        stage_name=f"stage4_json_harness_{bundle.item.fault_code}",
        fn=_run_stage4_harness_once,
        oom_retries=2,
        other_retries=1,
        trace_id=trace_id,
        audit_config=resources.config,
    )
    return _anchor_subtree_top_label(subtree, bundle.canonical_fault_label, bundle.item.fault_code)


def _process_stage4_batch(
    batch: List[_Stage4PromptBundle],
    resources: GlobalResources,
    checkpoint_key: str,
    trace_id: str,
) -> List[Stage4CodeResult]:
    """Phase-B for a batch of bundles: attempt batched generation, degrade to individual on any failure.

    Retry policy:
    - Batch generation fails (OOM, etc.)  → fall through to individual for ALL items in batch.
    - Batch succeeds but item i JSON is invalid → retry item i individually with same prompt.
    - Individual retry also fails          → emit placeholder leaf.
    """
    results: List[Stage4CodeResult] = []

    # Attempt batched generation for the whole batch.
    prompts = [b.user_prompt for b in batch]
    system_prompts = [b.system_prompt for b in batch]
    raw_responses: Optional[List[str]] = None
    try:
        raw_responses = _batch_llm_generate(
            resources,
            prompts,
            system_prompts,
            generation_config=resources.config.stage_generation.stage4,
        )
    except Exception as batch_exc:
        emit_audit_event(
            resources.config, trace_id,
            "stage4_batch_generate", "batch_generate_failed",
            level="warn",
            batchSize=len(batch),
            errorType=type(batch_exc).__name__,
            error=str(batch_exc),
        )
        stage_boundary_cleanup("stage4_batch_oom_cleanup")

    for i, bundle in enumerate(batch):
        item = bundle.item
        tree: Optional[Dict[str, Any]] = None
        status = "ok"
        error = ""

        # Try to use the batch response for this item.
        if raw_responses is not None:
            raw = raw_responses[i]
            try:
                parsed = parse_json_with_fallbacks(raw)
                if isinstance(parsed, dict):
                    tree = _anchor_subtree_top_label(parsed, bundle.canonical_fault_label, item.fault_code)
            except Exception:
                tree = None  # fall through to individual retry

        # Individual fallback: either batch failed entirely, or this item's response was bad.
        if tree is None:
            try:
                tree = _build_stage4_subtree_from_bundle(bundle, resources, trace_id)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                tree = _build_placeholder_leaf(item.fault_code, error)
                status = "failed"

        if status == "ok":
            resources.checkpoint_store.save_ok(checkpoint_key, item.fault_code, tree)
        else:
            resources.checkpoint_store.save_failed(checkpoint_key, item.fault_code, error)

        results.append(Stage4CodeResult(
            code=item.fault_code,
            fault=item.fault,
            tree=tree,
            status=status,
            error=error,
            from_checkpoint=False,
        ))

    return results


def _parse_fault_item(
    raw: Dict[str, Any],
    default_module: str,
    default_root: str,
) -> Optional[FaultCodeItem]:
    """Parse a fault item dict using canonical field names only."""
    fault_code = str(raw.get("faultCode") or "").strip()
    if not fault_code:
        return None
    fault = str(raw.get("fault") or "").strip()
    module = str(raw.get("module") or "").strip() or default_module
    root = str(raw.get("root") or "").strip() or default_root
    return FaultCodeItem(
        fault_code=fault_code,
        fault=_build_fault_text(fault_code, fault),
        module=module,
        root=root,
    )


def _build_stage1_from_fault_map(fault_code_map: Dict[str, Any], top_event: str) -> List[FaultCodeItem]:
    items: List[FaultCodeItem] = []
    default_root = top_event.strip() or "系统故障(root)"

    for map_key, map_value in fault_code_map.items():
        map_key_text = str(map_key).strip()
        map_key_code = map_key_text
        default_module = "未分类模块"

        if isinstance(map_value, list):
            for entry in map_value:
                if isinstance(entry, dict):
                    normalized = _parse_fault_item(entry, default_module, default_root)
                    if normalized:
                        items.append(normalized)
                        continue

                scalar_item = _build_fault_item_from_text(
                    text=str(entry or ""),
                    default_module=default_module,
                    default_root=default_root,
                    fallback_code=map_key_code,
                )
                if scalar_item:
                    items.append(scalar_item)
            continue

        if isinstance(map_value, dict):
            normalized = _parse_fault_item(map_value, default_module, default_root)
            if normalized:
                items.append(normalized)
                continue

            # Compatibility path: support {"F01000": "描述"} and nested dict forms.
            for nested_key, nested_value in map_value.items():
                nested_key_text = str(nested_key or "").strip()
                nested_code = nested_key_text

                if isinstance(nested_value, dict):
                    nested_item = _parse_fault_item(
                        nested_value,
                        default_module,
                        default_root,
                    )
                    if nested_item:
                        items.append(nested_item)
                    continue

                scalar_item = _build_fault_item_from_text(
                    text=str(nested_value if nested_value is not None else nested_key_text),
                    default_module=default_module,
                    default_root=default_root,
                    fallback_code=nested_code or map_key_code,
                )
                if scalar_item:
                    items.append(scalar_item)
            continue

        scalar_item = _build_fault_item_from_text(
            text=str(map_value or ""),
            default_module=default_module,
            default_root=default_root,
            fallback_code=map_key_code,
        )
        if scalar_item:
            items.append(scalar_item)

    return items


def stage1_extract_fault_codes(request: FaultTreeRequest, resources: GlobalResources) -> Stage1Result:
    default_root = request.topEvent.strip() or "系统故障(root)"
    user_requirements = str(request.userRequirements or "").strip()
    user_requirement_prompt = (
        f"\n【用户特定要求 (User Requirements) 必须严格遵守】:\n{user_requirements}\n"
        if user_requirements
        else ""
    )
    filename = request.filename or "驱动系统故障数据汇总"
    candidate_codes: List[str] = []
    source_path = "faultCodeMap" if request.faultCodeMap else "llm"
    stage1_model_analysis: Dict[str, Any] = {
        "stage": "stage1_extract_fault_codes",
        "traceId": request.traceId,
        "sourcePath": source_path,
    }
    stage1_prompt_trace: List[Dict[str, Any]] = []

    if request.faultCodeMap:
        fault_items = _build_stage1_from_fault_map(request.faultCodeMap, request.topEvent)
        stage1_model_analysis["llmInputMode"] = "faultCodeMap"
        stage1_model_analysis["faultCodeMapInput"] = copy.deepcopy(request.faultCodeMap)
        stage1_model_analysis["llmParsed"] = None
        candidate_codes = list(
            dict.fromkeys(
                str(item.fault_code or "").strip()
                for item in fault_items
                if str(item.fault_code or "").strip()
            )
        )
        stage1_model_analysis["candidateCodes"] = list(candidate_codes)
    else:
        # Single-pass extraction aligned with run_pipeline2 style.
        stage1_system_prompt = _build_stage1_system_prompt(
            default_root,
            user_requirement_prompt,
            filename,
        )
        stage1_generation = resources.config.stage_generation.stage1

        def _cls_llm(user_prompt: str, system_prompt: str) -> str:
            return _llm_generate(
                resources,
                user_prompt,
                system_prompt,
                generation_config=stage1_generation,
            )

        parsed = run_json_harness(
            llm_call=_cls_llm,
            user_prompt=request.docsContext,
            system_prompt=stage1_system_prompt,
            trace_id=request.traceId,
            stage_name="stage1_extract_fault_codes",
            audit_config=resources.config,
            prompt_trace=stage1_prompt_trace,
        )
        stage1_model_analysis["llmInputMode"] = "docsContext"
        stage1_model_analysis["llmParsed"] = copy.deepcopy(parsed)
        if isinstance(parsed, dict) and isinstance(parsed.get("faults"), list):
            parsed_items = parsed.get("faults") or []
        elif isinstance(parsed, list):
            parsed_items = parsed
        else:
            raise ValueError("stage1 expects a JSON array")
        candidate_codes = list(
            dict.fromkeys(
                str(item.get("faultCode") or "").strip()
                for item in parsed_items
                if isinstance(item, dict) and str(item.get("faultCode") or "").strip()
            )
        )
        stage1_model_analysis["candidateCodes"] = list(candidate_codes)

        fault_items = []
        for item in parsed_items:
            if isinstance(item, dict):
                normalized = _parse_fault_item(item, "未分类模块", default_root)
                if normalized:
                    fault_items.append(normalized)
                    continue

                # Compatibility path: single-item dict mapping like {"F01000": "xxx"}
                for key, value in item.items():
                    fallback_code = str(key or "").strip()
                    scalar_item = _build_fault_item_from_text(
                        text=str(value if value is not None else key),
                        default_module="未分类模块",
                        default_root=default_root,
                        fallback_code=fallback_code,
                    )
                    if scalar_item:
                        fault_items.append(scalar_item)
                continue

            scalar_item = _build_fault_item_from_text(
                text=str(item or ""),
                default_module="未分类模块",
                default_root=default_root,
            )
            if scalar_item:
                fault_items.append(scalar_item)

    if not fault_items:
        if request.faultCodeMap:
            raise ValueError("stage1 produced no fault codes from faultCodeMap")
        raise ValueError("stage1 produced no fault codes")

    raw_code_to_modules: Dict[str, List[str]] = {}
    code_to_fault_variants: Dict[str, List[str]] = {}
    for item in fault_items:
        code = str(item.fault_code or "").strip()
        if not code:
            continue

        module = str(item.module or "").strip() or "未分类模块"
        fault_text = _build_fault_text(code, item.fault)

        module_list = raw_code_to_modules.setdefault(code, [])
        if module not in module_list:
            module_list.append(module)

        fault_variants = code_to_fault_variants.setdefault(code, [])
        if fault_text not in fault_variants:
            fault_variants.append(fault_text)

    deduped: List[FaultCodeItem] = []
    seen_code_keys: Set[str] = set()
    before_dedup_count = len(fault_items)
    for item in fault_items:
        code_key = _normalize_code_token(item.fault_code)
        if not code_key or code_key in seen_code_keys:
            continue
        seen_code_keys.add(code_key)
        deduped.append(item)

    candidate_gap_count = 0
    rescue_attempted_count = 0
    rescue_added_count = 0
    rescue_fallback_added_count = 0

    module_to_faults: Dict[str, List[str]] = {}
    module_to_codes: Dict[str, List[str]] = {}
    canonical_code_to_fault: Dict[str, str] = {}
    fault_code_list: List[str] = [item.fault_code for item in deduped]
    code_to_modules: Dict[str, List[str]] = {
        code: list(modules)
        for code, modules in raw_code_to_modules.items()
    }

    if not bool(resources.config.dedup.canonical_single_node_enabled):
        code_to_modules = {}
        for item in deduped:
            module = str(item.module or "").strip() or "未分类模块"
            code_to_modules[item.fault_code] = [module]

    for code in fault_code_list:
        variants = code_to_fault_variants.get(code) or []
        canonical_code_to_fault[code] = variants[0] if variants else f"{code}故障"

    for code in fault_code_list:
        for module in code_to_modules.get(code, ["未分类模块"]):
            module_to_codes.setdefault(module, []).append(code)
            module_to_faults.setdefault(module, []).append(canonical_code_to_fault[code])

    fault_list: List[str] = [canonical_code_to_fault[code] for code in fault_code_list]
    code_to_fault: Dict[str, str] = dict(canonical_code_to_fault)

    multi_module_records = [
        f"{code}:{','.join(modules)}"
        for code, modules in raw_code_to_modules.items()
        if len(modules) > 1
    ]
    if multi_module_records:
        emit_audit_event(
            resources.config,
            request.traceId,
            "stage1_extract_fault_codes",
            "same_code_multi_module_detected",
            level="warn",
            multiModuleCodeCount=len(multi_module_records),
            items=summarize_list(resources.config, multi_module_records),
            dedupSchemaVersion=resources.config.dedup.schema_version,
        )

    multi_label_records = [
        f"{code}:{' | '.join(values)}"
        for code, values in code_to_fault_variants.items()
        if len(values) > 1
    ]
    if multi_label_records:
        emit_audit_event(
            resources.config,
            request.traceId,
            "stage1_extract_fault_codes",
            "same_code_multi_label_detected",
            level="warn",
            multiLabelCodeCount=len(multi_label_records),
            items=summarize_list(resources.config, multi_label_records),
            dedupSchemaVersion=resources.config.dedup.schema_version,
        )

    final_code_set = set(fault_code_list)
    final_code_keys = {_normalize_code_token(code) for code in fault_code_list if str(code or "").strip()}
    candidate_code_key_map = {
        _normalize_code_token(code): code
        for code in candidate_codes
        if str(code or "").strip()
    }
    candidate_only_codes = [
        candidate_code_key_map[key]
        for key in sorted(candidate_code_key_map.keys())
        if key not in final_code_keys
    ]
    candidate_key_set = set(candidate_code_key_map.keys())
    final_only_codes = [
        code
        for code in sorted(final_code_set)
        if _normalize_code_token(code) not in candidate_key_set
    ]
    candidate_minus_final_count = len(candidate_only_codes)
    emit_audit_event(
        resources.config,
        request.traceId,
        "stage1_extract_fault_codes",
        "fault_code_output_audit",
        sourcePath=source_path,
        candidateCodeCount=len(candidate_codes),
        faultCodeCount=len(fault_code_list),
        candidateMinusFinalCount=candidate_minus_final_count,
        candidateGapCount=candidate_gap_count,
        rescueAttemptedCount=rescue_attempted_count,
        rescueAddedCount=rescue_added_count,
        rescueFallbackAddedCount=rescue_fallback_added_count,
        dedupBefore=before_dedup_count,
        dedupAfter=len(deduped),
        candidateOnly=summarize_list(resources.config, candidate_only_codes),
        finalOnly=summarize_list(resources.config, final_only_codes),
        dedupSchemaVersion=resources.config.dedup.schema_version,
    )

    top_event = request.topEvent.strip() or deduped[0].root or "系统故障(root)"
    stage1_model_analysis["sourcePath"] = source_path
    stage1_model_analysis["inputPrompts"] = stage1_prompt_trace
    stage1_model_analysis["finalFaultItems"] = [
        _fault_item_to_dict(item)
        for item in deduped
    ]
    stage1_model_analysis["output"] = {
        "llmParsed": copy.deepcopy(stage1_model_analysis.get("llmParsed")),
        "finalFaultItems": copy.deepcopy(stage1_model_analysis.get("finalFaultItems", [])),
        "sourcePath": source_path,
    }
    return Stage1Result(
        fault_items=deduped,
        fault_code_list=fault_code_list,
        fault_list=fault_list,
        module_to_faults=module_to_faults,
        module_to_codes=module_to_codes,
        code_to_modules=code_to_modules,
        code_to_fault=code_to_fault,
        canonical_code_to_fault=canonical_code_to_fault,
        top_event=top_event,
        candidate_code_count=len(candidate_codes),
        candidate_minus_final_count=candidate_minus_final_count,
        candidate_gap_count=candidate_gap_count,
        rescue_attempted_count=rescue_attempted_count,
        rescue_added_count=rescue_added_count,
        rescue_fallback_added_count=rescue_fallback_added_count,
        source_path=source_path,
        model_analysis=stage1_model_analysis,
    )


def _build_stage2_placeholder_lookup(stage1: Stage1Result) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for code, fault in stage1.canonical_code_to_fault.items():
        code_text = str(code or "").strip()
        fault_text = str(fault or "").strip()
        if not code_text:
            continue

        lookup[code_text] = code_text
        lookup[_normalize_text(code_text)] = code_text

        if fault_text:
            lookup[fault_text] = code_text
            lookup[_normalize_text(fault_text)] = code_text
    return lookup


def _resolve_stage2_placeholder_code(placeholder: str, lookup: Dict[str, str]) -> str:
    raw = str(placeholder or "").strip()
    if not raw:
        return ""

    direct = lookup.get(raw)
    if direct:
        return direct

    normalized = lookup.get(_normalize_text(raw))
    if normalized:
        return normalized

    return raw


def stage2_build_skeleton(stage1: Stage1Result, resources: GlobalResources, trace_id: str = "") -> Stage2Result:
    # Keep an LLM-driven conversion path to preserve run_pipeline2 behavior boundary.
    llm_input = [
        {
            "faultCode": item.fault_code,
            "fault": item.fault,
            "module": item.module,
            "root": item.root,
        }
        for item in stage1.fault_items
    ]

    stage2_model_analysis: Dict[str, Any] = {
        "stage": "stage2_build_skeleton",
        "traceId": trace_id,
        "source": "llm",
        "llmInput": copy.deepcopy(llm_input),
    }
    stage2_prompt_trace: List[Dict[str, Any]] = []

    parsed_tree: Dict[str, Any]
    try:
        stage2_generation = resources.config.stage_generation.stage2
        parsed_tree = run_json_harness(
            llm_call=lambda user_prompt, system_prompt: _llm_generate(
                resources,
                user_prompt,
                system_prompt,
                generation_config=stage2_generation,
            ),
            user_prompt=json.dumps(llm_input, ensure_ascii=False),
            # system_prompt=_STAGE2_SYSTEM_PROMPT,
            system_prompt=_build_stage2_system_prompt(stage1.top_event),
            expected_type=dict,
            trace_id=trace_id,
            stage_name="stage2_build_skeleton",
            audit_config=resources.config,
            prompt_trace=stage2_prompt_trace,
        )
        stage2_model_analysis["llmParsed"] = copy.deepcopy(parsed_tree)
    except Exception as exc:
        # Deterministic fallback keeps stage2 stable when model output drifts.
        emit_audit_event(
            resources.config,
            trace_id,
            "stage2_build_skeleton",
            "fallback_deterministic_skeleton",
            level="warn",
            errorType=type(exc).__name__,
            error=str(exc),
        )
        stage2_model_analysis["source"] = "fallback_deterministic"
        stage2_model_analysis["llmParsed"] = None
        stage2_model_analysis["error"] = f"{type(exc).__name__}: {exc}"
        parsed_tree = {
            "label": stage1.top_event,
            "type": "Top Event",
            "logic_gate": "OR",
            "children": [
                {
                    "label": module,
                    "type": "Intermediate Events",
                    "logic_gate": "OR",
                    "children": faults,
                }
                for module, faults in stage1.module_to_faults.items()
            ],
        }
        stage2_model_analysis["fallbackSkeleton"] = copy.deepcopy(parsed_tree)

    warnings: List[str] = []
    placeholder_variants: List[str] = []
    unresolved_placeholders: List[str] = []
    dedup_in_module_count = 0
    lookup = _build_stage2_placeholder_lookup(stage1)
    lenient_match = bool(resources.config.dedup.stage2_placeholder_lenient_match)

    for child in parsed_tree.get("children", []):
        if not isinstance(child, dict):
            continue
        placeholders = child.get("children", [])
        if not isinstance(placeholders, list):
            continue

        normalized_placeholders: List[Any] = []
        seen_codes_in_module: Set[str] = set()
        for placeholder in placeholders:
            if not isinstance(placeholder, str):
                normalized_placeholders.append(placeholder)
                continue

            code = _resolve_stage2_placeholder_code(placeholder, lookup)
            canonical_fault = stage1.canonical_code_to_fault.get(code, "") if code else ""

            if not code or not canonical_fault:
                unresolved_placeholders.append(placeholder)
                warnings.append(f"[Warn] stage2_placeholder_unresolved raw={placeholder}")
                normalized_placeholders.append(placeholder)
                continue

            if code in seen_codes_in_module:
                dedup_in_module_count += 1
                continue
            seen_codes_in_module.add(code)

            if placeholder != canonical_fault:
                placeholder_variants.append(f"{code}:{placeholder} -> {canonical_fault}")

            if lenient_match:
                normalized_placeholders.append(canonical_fault)
            else:
                if placeholder != canonical_fault:
                    warnings.append(f"[Warn] stage2_placeholder_mismatch code={code}")
                normalized_placeholders.append(placeholder)

        child["children"] = normalized_placeholders

    for warning in warnings:
        print(warning)

    emit_audit_event(
        resources.config,
        trace_id,
        "stage2_build_skeleton",
        "skeleton_placeholder_warnings",
        warningCount=len(warnings),
        warnings=summarize_list(resources.config, warnings),
    )

    emit_audit_event(
        resources.config,
        trace_id,
        "stage2_build_skeleton",
        "placeholder_normalization_audit",
        lenientMatch=lenient_match,
        variantCount=len(placeholder_variants),
        unresolvedCount=len(unresolved_placeholders),
        dedupInModuleCount=dedup_in_module_count,
        variants=summarize_list(resources.config, placeholder_variants),
        unresolved=summarize_list(resources.config, unresolved_placeholders),
        dedupSchemaVersion=resources.config.dedup.schema_version,
    )

    stage2_model_analysis["normalizedSkeleton"] = copy.deepcopy(parsed_tree)
    stage2_model_analysis["placeholderWarnings"] = list(warnings)
    stage2_model_analysis["inputPrompts"] = stage2_prompt_trace
    stage2_model_analysis["output"] = {
        "llmParsed": copy.deepcopy(stage2_model_analysis.get("llmParsed")),
        "normalizedSkeleton": copy.deepcopy(parsed_tree),
        "placeholderWarnings": list(warnings),
    }

    return Stage2Result(
        skeleton_tree=parsed_tree,
        placeholder_warnings=warnings,
        model_analysis=stage2_model_analysis,
    )


def stage3_chunk_and_index(request: FaultTreeRequest, resources: GlobalResources) -> Stage3Result:
    chunk_records = split_into_chunk_records(
        request.docsContext,
        delimiter=resources.config.chunk_delimiter,
    )
    if not chunk_records:
        raise ValueError("stage3 split result is empty")

    fault_chunks, general_chunks = classify_chunk_records(chunk_records)
    fault_indices = {item.index for item in fault_chunks}

    def _build_payload() -> IndexBuildPayload:
        embeddings = build_embeddings(
            resources.embedding_model,
            chunk_records,
            batch_size=resources.config.embedding_batch_size,
        )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for record in chunk_records:
            ids.append(str(record.index))
            documents.append(record.text)
            bucket = "fault_codes_db" if record.index in fault_indices else "general_context_db"
            metadatas.append(
                {
                    "chunk_index": record.index,
                    "bucket": bucket,
                    "sentence_start": record.sentence_start,
                    "sentence_end": record.sentence_end,
                }
            )

        return IndexBuildPayload(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            fault_count=len(fault_chunks),
            general_count=len(general_chunks),
        )

    index_handle = resources.index_cache.get_or_build(
        docs_context=request.docsContext,
        payload_builder=_build_payload,
        skip_dynamic_indexing=bool(request.skipDynamicIndexing),
    )

    from_cache = index_handle.persisted and index_handle.payload is None
    return Stage3Result(
        index_handle=index_handle,
        chunk_records=chunk_records,
        fault_chunks=fault_chunks,
        general_chunks=general_chunks,
        chunk_count=index_handle.item_count,
        fault_chunk_count=index_handle.fault_count,
        general_chunk_count=index_handle.general_count,
        from_cache=from_cache,
    )


def stage4_generate_subtrees(
    request: FaultTreeRequest,
    stage1: Stage1Result,
    stage3: Stage3Result,
    resources: GlobalResources,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> Stage4Result:
    canonical_blob = json.dumps(
        sorted(stage1.canonical_code_to_fault.items()),
        ensure_ascii=False,
        sort_keys=True,
    )
    checkpoint_key = resources.checkpoint_store.derive_checkpoint_key(request.docsContext, canonical_blob)
    total = len(stage1.fault_items)
    periodic_cleanup = max(1, resources.config.stage4.periodic_cleanup_every)

    results: List[Stage4CodeResult] = []
    stage_boundary_cleanup("stage4_start")
    emit_audit_event(
        resources.config,
        request.traceId,
        "stage4_serial_rag",
        "stage4_dispatch_start",
        expectedFaultCodeCount=total,
        checkpointKey=checkpoint_key,
    )

    # Phase-A: split checkpoint hits from items that need generation; build RAG prompts.
    bundles: List[_Stage4PromptBundle] = []  # items that need LLM generation
    for item in stage1.fault_items:
        canonical_fault_label = stage1.canonical_code_to_fault.get(item.fault_code, item.fault)
        checkpoint = resources.checkpoint_store.load(checkpoint_key, item.fault_code)
        if checkpoint and checkpoint.status == "ok" and isinstance(checkpoint.tree, dict):
            tree = _anchor_subtree_top_label(checkpoint.tree, canonical_fault_label, item.fault_code)
            results.append(Stage4CodeResult(
                code=item.fault_code,
                fault=item.fault,
                tree=tree,
                status="ok",
                error="",
                from_checkpoint=True,
            ))
        else:
            try:
                bundle = _retrieve_stage4_prompt(
                    item=item,
                    stage3=stage3,
                    resources=resources,
                    known_fault_codes=stage1.fault_code_list,
                    canonical_fault_label=canonical_fault_label,
                    trace_id=request.traceId,
                    user_config=request.config,
                )
                bundles.append(bundle)
            except Exception as exc:
                # Retrieval itself failed (embedding model error, etc.) → placeholder immediately.
                error = f"{type(exc).__name__}: {exc}"
                tree = _build_placeholder_leaf(item.fault_code, error)
                resources.checkpoint_store.save_failed(checkpoint_key, item.fault_code, error)
                results.append(Stage4CodeResult(
                    code=item.fault_code,
                    fault=item.fault,
                    tree=tree,
                    status="failed",
                    error=error,
                    from_checkpoint=False,
                ))

    done = len(results)
    if on_progress and done:
        on_progress(done, total, f"Stage 4: {done}/{total} from checkpoint")

    # Phase-B: batched LLM generation.
    batch_size = max(1, resources.config.stage4.batch_size)
    for batch_start in range(0, len(bundles), batch_size):
        batch = bundles[batch_start: batch_start + batch_size]
        batch_results = _process_stage4_batch(batch, resources, checkpoint_key, request.traceId)
        results.extend(batch_results)

        done = len(results)
        if on_progress:
            last_code = batch[-1].item.fault_code
            on_progress(done, total, f"Stage 4: {last_code} ({done}/{total})")

        batch_index = batch_start // batch_size
        if batch_index % periodic_cleanup == 0:
            stage_boundary_cleanup(f"stage4_periodic_batch_{batch_index}")

    stage_boundary_cleanup("stage4_complete")

    # Restore original fault_items order (checkpoint hits were appended first).
    order = {item.fault_code: idx for idx, item in enumerate(stage1.fault_items)}
    results.sort(key=lambda r: order.get(r.code, len(order)))

    ok_count = sum(1 for item in results if item.status == "ok")
    failed_count = len(results) - ok_count
    checkpoint_hit_count = sum(1 for item in results if item.from_checkpoint)

    emit_audit_event(
        resources.config,
        request.traceId,
        "stage4_serial_rag",
        "stage4_dispatch_complete",
        expectedFaultCodeCount=total,
        resultCount=len(results),
        okCount=ok_count,
        failedCount=failed_count,
        checkpointHitCount=checkpoint_hit_count,
    )

    return Stage4Result(
        checkpoint_key=checkpoint_key,
        results=results,
        ok_count=ok_count,
        failed_count=failed_count,
        checkpoint_hit_count=checkpoint_hit_count,
    )
