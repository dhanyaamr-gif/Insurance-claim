from pydantic import BaseModel, ConfigDict, Field

from .common_evidence import EvidenceBase, SourceReference, BoundingBox


class DamageObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    component: str
    damage_type: str
    severity: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None
    segmentation_reference: str | None = None


class AccidentImageAnalysis(EvidenceBase):
    image_id: str
    detected_components: list[str] = Field(default_factory=list)
    observations: list[DamageObservation] = Field(default_factory=list)
    contextual_description: str | None = None
    metadata: dict[str, str | int | float | None] = Field(default_factory=dict)
    evidence_limitations: list[str] = Field(default_factory=list)
    duplicate_indicators: dict[str, bool | str | float] = Field(default_factory=dict)
