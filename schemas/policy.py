from pydantic import BaseModel, ConfigDict, Field

from .common_evidence import EvidenceBase, SourceReference


class PolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str
    conclusion: str
    confidence: float = Field(ge=0.0, le=1.0)
    clauses: list[SourceReference] = Field(default_factory=list)
    insufficient_evidence: bool = False
