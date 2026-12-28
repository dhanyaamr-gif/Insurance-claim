from datetime import date, datetime

from pydantic import BaseModel, ConfigDict

from .common_evidence import EvidenceBase


class PoliceReport(EvidenceBase):
    model_config = ConfigDict(extra="forbid")
    report_number: str | None = None
    incident_datetime: datetime | None = None
    incident_location: str | None = None
    vehicle_registration: str | None = None
    vehicle_details: dict[str, str] = {}
    collision_type: str | None = None
    accident_description: str | None = None
    reported_damage: list[str] = []
