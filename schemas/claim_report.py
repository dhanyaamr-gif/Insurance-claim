from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .common_evidence import EvidenceStatus, SourceReference
from .verification import CrossEvidenceVerification


class ClaimInvestigationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    evidence_summaries: dict[str, str] = Field(default_factory=dict)
    detected_vehicle_damage: list[dict] = Field(default_factory=list)
    extracted_invoice_items: list[dict] = Field(default_factory=list)
    relevant_policy_clauses: list[SourceReference] = Field(default_factory=list)
    cross_evidence_verifications: list[CrossEvidenceVerification] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    unsupported_repair_items: list[str] = Field(default_factory=list)
    repair_cost_benchmarks: list[dict] = Field(default_factory=list)
    fraud_risk_indicators: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    recommended_eligible_amounts: dict[str, str] = Field(default_factory=dict)
    source_linked_explanations: list[SourceReference] = Field(default_factory=list)
    human_review_required: bool = True
