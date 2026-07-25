from __future__ import annotations

from app.db.models import DocType
from app.documents.checklist import missing_documents

_TREATING = {
    "body_parts_injured": ["neck"],
    "currently_treating": True,
    "medical_specials_to_date": 9000,
    "police_report_filed": True,
    "defendant_policy_limits": None,
    "liability_clarity": "CLEAR",
}


def _types(facts: dict, received: set[DocType] | None = None) -> list[DocType]:
    return [d.doc_type for d in missing_documents(facts, received or set())]


def test_asks_for_bills_records_and_the_report() -> None:
    asked = _types(_TREATING)
    assert DocType.MEDICAL_BILL in asked
    assert DocType.MEDICAL_RECORD in asked
    assert DocType.POLICE_REPORT in asked
    assert DocType.INSURANCE_CARD in asked  # limits unknown


def test_received_documents_drop_off_the_list() -> None:
    asked = _types(_TREATING, {DocType.POLICE_REPORT, DocType.MEDICAL_BILL})
    assert DocType.POLICE_REPORT not in asked
    assert DocType.MEDICAL_BILL not in asked


def test_rules_that_do_not_apply_do_not_fire() -> None:
    asked = _types(
        {
            "body_parts_injured": [],
            "medical_specials_to_date": 0,
            "currently_treating": False,
            "police_report_filed": False,
            "defendant_policy_limits": 100_000,
            "liability_clarity": "CLEAR",
            "lost_wages": None,
        }
    )
    assert DocType.POLICE_REPORT not in asked
    assert DocType.INSURANCE_CARD not in asked
    assert DocType.PHOTO_SCENE not in asked
    assert DocType.PAYSTUB not in asked
    assert DocType.MEDICAL_RECORD not in asked
    # Identity is always needed.
    assert asked == [DocType.DL]


def test_unclear_liability_asks_for_scene_photos() -> None:
    assert DocType.PHOTO_SCENE in _types({**_TREATING, "liability_clarity": "DISPUTED"})


def test_wage_claim_asks_for_a_paystub() -> None:
    assert DocType.PAYSTUB in _types({**_TREATING, "lost_wages": 3200})
