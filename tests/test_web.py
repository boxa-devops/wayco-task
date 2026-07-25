"""Smoke tests for the web surfaces, per the conventions -- plus one test that
is not a smoke test: the approval gate must not fire on a single click.
"""

from __future__ import annotations

import base64
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select
from starlette.testclient import TestClient

from app.comms.sms import opted_out
from app.config import settings
from app.db.models import (
    Approval,
    ApprovalAction,
    Case,
    CaseStatus,
    CaseType,
    FactSource,
    Tenant,
)
from app.db.session import SessionLocal, tenant_session
from app.facts.keys import FactKey
from app.facts.store import write_fact
from app.main import app

TENANT = uuid.UUID(settings.DEFAULT_TENANT_ID)
VOICE = FactSource.VOICE_TOOL_CALL
DOC = FactSource.DOCUMENT_EXTRACTION


@pytest.fixture()
def case_id() -> Iterator[uuid.UUID]:
    """One case carrying a real conflict: the caller said the 12th, the police
    report says the 14th."""
    with SessionLocal() as plain:
        if plain.get(Tenant, TENANT) is None:
            plain.add(Tenant(id=TENANT, name="Test Firm"))
            plain.commit()

    with tenant_session() as session:
        case = Case(
            tenant_id=TENANT,
            status=CaseStatus.SCREENING,
            case_type=CaseType.MVA,
            caller_name="Conflict Carla",
        )
        session.add(case)
        session.flush()
        write_fact(session, case.id, FactKey.DATE_OF_LOSS, "2025-03-12", 0.8, VOICE)
        write_fact(session, case.id, FactKey.DATE_OF_LOSS, "2025-03-14", 0.95, DOC)
        write_fact(session, case.id, FactKey.INCIDENT_STATE, "CA", 0.9, VOICE)
        write_fact(session, case.id, FactKey.AT_FAULT_PARTY, "OTHER_PARTY", 0.9, VOICE)
        # Enough coverage detail for the LOR gate to have something to write.
        write_fact(session, case.id, FactKey.DEFENDANT_INSURER, "State Farm", 0.9, VOICE)
        write_fact(session, case.id, FactKey.BODY_PARTS_INJURED, ["neck"], 0.9, VOICE)
        write_fact(
            session, case.id, FactKey.MEDICAL_SPECIALS_TO_DATE, 12000, 0.8, VOICE
        )
        session.commit()
        new_id = case.id

    yield new_id

    with tenant_session() as session:
        session.execute(delete(Case).where(Case.id == new_id))
        session.commit()


def test_voice_page_serves_and_wires_the_socket() -> None:
    with TestClient(app) as client:
        response = client.get("/voice")

    assert response.status_code == 200
    assert "/voice/ws" in response.text


def test_queue_lists_the_case(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        response = client.get("/cases")

    assert response.status_code == 200
    assert "Conflict Carla" in response.text
    assert f"/cases/{case_id}" in response.text


def test_queue_filter_returns_rows_only(case_id: uuid.UUID) -> None:
    """HTMX asks for the tbody, not the page."""
    with TestClient(app) as client:
        response = client.get("/cases", params={"status": "SCREENING"},
                              headers={"HX-Request": "true"})

    assert response.status_code == 200
    assert "<html" not in response.text
    assert "Conflict Carla" in response.text


def test_case_detail_renders_the_conflict(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        response = client.get(f"/cases/{case_id}")

    assert response.status_code == 200
    text = response.text
    # Both values, both sources, and which one won.
    assert "2025-03-12" in text
    assert "2025-03-14" in text
    assert "DOCUMENT_EXTRACTION" in text
    assert "VOICE_TOOL_CALL" in text
    assert "USING THIS" in text
    assert "outranks" in text
    # The estimate never leaves the building unlabelled.
    assert "Internal only" in text


def test_case_detail_renders_the_document_loop(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        text = client.get(f"/cases/{case_id}").text

    assert "Document loop" in text
    # Plain nouns, not "documentation" -- and derived: an MVA is asked for the
    # insurance card, a claimant with injuries for medical records.
    assert "insurance card" in text
    assert "medical records" in text
    assert "NOT_REQUESTED" in text
    assert f"/cases/{case_id}/documents" in text  # the upload endpoint
    assert "Request by SMS" in text


def test_upload_rejects_a_bad_payload(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        bad = client.post(
            f"/cases/{case_id}/documents",
            json={"filename": "x.png", "content_base64": "not base64!"},
        )
        missing = client.post(
            "/cases/00000000-0000-0000-0000-000000000000/documents",
            json={"filename": "x.png", "content_base64": ""},
        )

    assert bad.status_code == 400
    assert missing.status_code == 404


def test_unreadable_upload_is_stored_and_flagged_not_dropped(
    case_id: uuid.UUID,
) -> None:
    """A four-byte "photo" is a rejection with a reason, not an exception --
    and it does not mark anything as received."""
    with TestClient(app) as client:
        response = client.post(
            f"/cases/{case_id}/documents",
            json={
                "filename": "blurry.png",
                "content_type": "image/png",
                "content_base64": base64.b64encode(b"tiny").decode(),
            },
        )
        body = response.json()
        assert response.status_code == 200
        assert body["rejected"] is True
        assert body["doc_type"] == "UNKNOWN"
        assert body["facts_written"] == []

        # It is on the page, so the firm can see the claimant did try.
        assert "Document rejected" in client.get(f"/cases/{case_id}").text


def test_inbound_stop_opts_the_case_out(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/comms/inbound",
            json={"case_id": str(case_id), "from": "+13105550000", "body": "STOP"},
        )
        assert response.status_code == 200
        assert response.json()["opted_out"] is True

        text = client.get(f"/cases/{case_id}").text

    assert "texted STOP" in text
    with tenant_session() as session:
        assert opted_out(session, case_id) is True


def test_approval_needs_two_clicks(case_id: uuid.UUID) -> None:
    """The first click records a request and nothing else. Only the second
    grants it and moves the case."""
    with TestClient(app) as client:
        first = client.post(f"/cases/{case_id}/approvals/SEND_LOR")
        assert first.status_code == 200
        assert "Confirm" in first.text

        with tenant_session() as session:
            approval = session.scalars(
                select(Approval).where(Approval.case_id == case_id)
            ).one()
            assert approval.action is ApprovalAction.SEND_LOR
            assert approval.granted is None, "one click must not grant"
            assert session.get(Case, case_id).status is CaseStatus.SCREENING
            approval_id = approval.id

        second = client.post(f"/approvals/{approval_id}/grant")
        assert second.status_code == 200

    with tenant_session() as session:
        approval = session.get(Approval, approval_id)
        assert approval.granted is True
        assert approval.decided_at is not None
        assert session.get(Case, case_id).status is CaseStatus.LOR_SENT


def test_approval_can_be_cancelled(case_id: uuid.UUID) -> None:
    with TestClient(app) as client:
        client.post(f"/cases/{case_id}/approvals/REJECT_CASE")
        with tenant_session() as session:
            approval_id = session.scalars(
                select(Approval).where(Approval.case_id == case_id)
            ).one().id
        client.post(f"/approvals/{approval_id}/cancel")

    with tenant_session() as session:
        assert session.get(Approval, approval_id).granted is False
        # A declined rejection leaves the case exactly where it was.
        assert session.get(Case, case_id).status is CaseStatus.SCREENING
