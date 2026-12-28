from decimal import Decimal

from schemas import (
    AccidentImageAnalysis,
    ClaimInvestigationReport,
    CrossEvidenceVerification,
    EvidenceStatus,
    PoliceReport,
    RepairInvoice,
)


def test_decimal_invoice_and_arithmetic_fields() -> None:
    invoice = RepairInvoice(
        evidence_id="inv-1",
        invoice_number="INV-001",
        claimed_total=Decimal("1500.00"),
    )
    assert invoice.claimed_total == Decimal("1500.00")


def test_cross_evidence_insufficient_status_is_valid() -> None:
    verification = CrossEvidenceVerification(
        verification_id="photo-invoice-1",
        compared_evidence=["photograph", "repair invoice"],
        missing_information=["component line-item evidence"],
        status=EvidenceStatus.INSUFFICIENT_EVIDENCE,
        confidence=0.25,
        recommended_review_action="Obtain the missing evidence",
    )
    assert verification.status is EvidenceStatus.INSUFFICIENT_EVIDENCE


def test_phase1_schemas_round_trip() -> None:
    image = AccidentImageAnalysis(evidence_id="ev-1", image_id="img-1")
    report = PoliceReport(evidence_id="ev-2", report_number="PR-1")
    claim = ClaimInvestigationReport(claim_id="claim-1")
    assert image.image_id == "img-1"
    assert report.report_number == "PR-1"
    assert claim.human_review_required is True
