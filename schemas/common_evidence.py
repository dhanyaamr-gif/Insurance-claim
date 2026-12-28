from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvidenceStatus(str, Enum):
    CONSISTENT = "CONSISTENT"
    CONTRADICTORY = "CONTRADICTORY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    source_type: str
    page: int | None = None
    image_id: str | None = None
    bbox: list[float] | None = None
    excerpt: str | None = None
    sha256: str | None = None


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x1: float
    y1: float
    x2: float
    y2: float


class EvidenceBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    claim_id: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    source_references: list[SourceReference] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
