from pydantic import BaseModel, ConfigDict, Field

from .common_evidence import EvidenceStatus, SourceReference


class CrossEvidenceVerification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verification_id: str
    compared_evidence: list[str]
    matched_entities: list[str] = Field(default_factory=list)
    supporting_evidence: list[SourceReference] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    status: EvidenceStatus
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_review_action: str
