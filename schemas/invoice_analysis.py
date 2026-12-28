from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from .common_evidence import EvidenceBase, SourceReference


class InvoiceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repair_item: str
    method: str | None = None
    quantity: Decimal = Field(default=Decimal("1"))
    unit_price: Decimal | None = None
    labour_cost: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None
    source_references: list[SourceReference] = Field(default_factory=list)


class RepairInvoice(EvidenceBase):
    invoice_number: str | None = None
    invoice_date: date | None = None
    workshop_name: str | None = None
    vehicle_registration: str | None = None
    vehicle_model: str | None = None
    items: list[InvoiceItem] = Field(default_factory=list)
    discount: Decimal | None = None
    claimed_total: Decimal | None = None
    arithmetic_valid: bool | None = None
