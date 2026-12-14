from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field


class FaultTreeConfigModel(BaseModel):
    """Worker-facing config contract for /generate/fault-tree."""

    model_config = ConfigDict(extra="forbid")

    quality: str = Field(default="balanced")
    model: str = Field(default="")
    depth: int = Field(default=4, ge=1, le=10)
    maxNodes: int = Field(default=30, ge=1, le=1000)


class FaultTreeRequest(BaseModel):
    """Request payload contract aligned to worker fields (plus optional projectId)."""

    model_config = ConfigDict(extra="forbid")

    docsContext: str = Field(min_length=1)
    projectId: str = Field(default="")
    topEvent: str = Field(default="")
    userRequirements: str = Field(default="")
    filename: str = Field(default="")
    faultCodeMap: Dict[str, Any] = Field(default_factory=dict)
    traceId: str = Field(default="")
    skipDynamicIndexing: bool = Field(default=False)
    config: FaultTreeConfigModel = Field(default_factory=FaultTreeConfigModel)


class ProgressEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["progress"] = "progress"
    stage: str
    progress: int
    message: str


class ResultEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["result"] = "result"
    faultTree: Dict[str, Any]
    faultCodes: List[str]
    accuracy: float = 0.0
    traceId: str
    summary: Dict[str, Any] = Field(default_factory=dict)


class ErrorEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["error"] = "error"
    message: str


def clamp_server_progress(value: int) -> int:
    """Server-side progress must stay in [0, 98] so worker owns 100%."""

    ivalue = int(value)
    if ivalue < 0:
        return 0
    if ivalue > 98:
        return 98
    return ivalue
