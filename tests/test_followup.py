"""The pure halves of the follow-up loop: what gets asked for, what state each
document is in, and the two limits that must hold (two nudges, and STOP)."""

from __future__ import annotations

import re

from app.comms.followup import (
    MAX_NUDGES,
    DOC_ASK,
    DOC_LABEL,
    DocState,
    _nudges_sent,
    fold_document_states,
    nudge_copy,
    request_copy,
    required_documents,
)
from app.comms.sms import is_stop
from app.db.models import CaseType, DocType, EventKind

MVA_FACTS = {
    "police_report_filed": True,
    "body_parts_injured": ["neck", "lower back"],
    "currently_treating": True,
    "lost_wages": 3_200,
    "liability_clarity": "CLEAR",
}


def _sms(doc: DocType, stage: DocState) -> tuple[EventKind, dict]:
    return (EventKind.SMS_SENT, {"doc_type": doc.value, "stage": stage.value})


def _received(doc: DocType) -> tuple[EventKind, dict]:
    return (EventKind.DOC_RECEIVED, {"doc_type": doc.value})


# --- required_documents ------------------------------------------------


def test_mva_asks_for_the_documents_an_mva_generates() -> None:
    docs = required_documents(CaseType.MVA, MVA_FACTS)
    assert DocType.POLICE_REPORT in docs  # one was filed
    assert DocType.INSURANCE_CARD in docs  # case type implies it
    assert DocType.MEDICAL_BILL in docs  # treating, specials unknown
    assert DocType.PAYSTUB in docs  # wages are being claimed


def test_no_police_report_is_never_chased_for_one() -> None:
    facts = MVA_FACTS | {"police_report_filed": False}
    assert DocType.POLICE_REPORT not in required_documents(CaseType.MVA, facts)


def test_slip_and_fall_does_not_ask_for_an_auto_insurance_card() -> None:
    facts = {"body_parts_injured": ["wrist"], "police_report_filed": False}
    docs = required_documents(CaseType.SLIP_AND_FALL, facts)
    assert DocType.PHOTO_SCENE in docs  # the hazard is the liability case
    assert DocType.INSURANCE_CARD not in docs


def test_no_wage_claim_means_no_paystub() -> None:
    facts = {k: v for k, v in MVA_FACTS.items() if k != "lost_wages"}
    assert DocType.PAYSTUB not in required_documents(CaseType.MVA, facts)


def test_returned_in_doctype_declaration_order() -> None:
    docs = required_documents(CaseType.MVA, MVA_FACTS)
    assert docs == sorted(docs, key=lambda d: list(DocType).index(d))


# --- the state machine -------------------------------------------------


def test_unasked_document_starts_at_not_requested() -> None:
    states = fold_document_states([DocType.MEDICAL_BILL], [])
    assert states[DocType.MEDICAL_BILL] is DocState.NOT_REQUESTED


def test_state_advances_with_each_send() -> None:
    events = [
        _sms(DocType.MEDICAL_BILL, DocState.REQUESTED),
        _sms(DocType.MEDICAL_BILL, DocState.NUDGED_1),
        _sms(DocType.MEDICAL_BILL, DocState.NUDGED_2),
    ]
    states = fold_document_states([DocType.MEDICAL_BILL], events)
    assert states[DocType.MEDICAL_BILL] is DocState.NUDGED_2


def test_received_outranks_a_nudge_that_was_in_flight() -> None:
    events = [
        _sms(DocType.MEDICAL_BILL, DocState.REQUESTED),
        _received(DocType.MEDICAL_BILL),
        _sms(DocType.MEDICAL_BILL, DocState.NUDGED_1),
    ]
    states = fold_document_states([DocType.MEDICAL_BILL], events)
    assert states[DocType.MEDICAL_BILL] is DocState.RECEIVED


def test_escalation_event_is_read_off_the_timeline() -> None:
    events = [
        _sms(DocType.POLICE_REPORT, DocState.NUDGED_2),
        (
            EventKind.HUMAN_ACTION,
            {"action": "document_escalated", "doc_type": DocType.POLICE_REPORT.value},
        ),
    ]
    states = fold_document_states([DocType.POLICE_REPORT], events)
    assert states[DocType.POLICE_REPORT] is DocState.ESCALATED_TO_HUMAN


def test_a_document_nobody_asked_for_can_still_arrive() -> None:
    states = fold_document_states([], [_received(DocType.PHOTO_INJURY)])
    assert states[DocType.PHOTO_INJURY] is DocState.RECEIVED


def test_events_for_other_documents_do_not_bleed_across() -> None:
    events = [_sms(DocType.PAYSTUB, DocState.NUDGED_2), _received(DocType.PAYSTUB)]
    states = fold_document_states([DocType.MEDICAL_BILL, DocType.PAYSTUB], events)
    assert states[DocType.MEDICAL_BILL] is DocState.NOT_REQUESTED
    assert states[DocType.PAYSTUB] is DocState.RECEIVED


def test_unknown_doc_type_in_a_payload_is_ignored_not_fatal() -> None:
    events = [(EventKind.DOC_RECEIVED, {"doc_type": "RETIRED_TYPE"})]
    assert fold_document_states([DocType.MEDICAL_BILL], events) == {
        DocType.MEDICAL_BILL: DocState.NOT_REQUESTED
    }


# --- the two limits ----------------------------------------------------


def test_nudge_count_stops_at_the_cap() -> None:
    events = [
        _sms(DocType.MEDICAL_BILL, DocState.REQUESTED),  # the ask is not a nudge
        _sms(DocType.MEDICAL_BILL, DocState.NUDGED_1),
        _sms(DocType.MEDICAL_BILL, DocState.NUDGED_2),
    ]
    assert _nudges_sent(events, DocType.MEDICAL_BILL) == MAX_NUDGES


def test_stop_keywords_are_recognised_however_they_are_typed() -> None:
    assert is_stop("STOP")
    assert is_stop(" stop! ")
    assert is_stop("Unsubscribe")
    assert not is_stop("stop sending me the police report one")
    assert not is_stop("here is the bill")


# --- copy --------------------------------------------------------------


def test_every_doc_type_has_copy_a_claimant_would_understand() -> None:
    for doc in DocType:
        if doc is DocType.UNKNOWN:
            continue
        assert doc in DOC_LABEL
        assert doc in DOC_ASK
        assert "document" not in DOC_LABEL[doc]


def test_copy_names_the_thing_and_honours_stop() -> None:
    ask = request_copy(DocType.POLICE_REPORT, "Dana")
    assert "Dana" in ask
    assert "police report" in ask
    assert "STOP" in ask

    second = nudge_copy(DocType.POLICE_REPORT, DocState.NUDGED_2)
    assert "police report" in second
    assert "STOP" in second


def test_copy_never_quotes_a_fee_or_predicts_an_outcome() -> None:
    forbidden = re.compile(
        r"[$%]|\b(settle\w*|worth|guarantee\w*|win|owed|compensation|damages)\b",
        re.IGNORECASE,
    )
    for doc in DOC_ASK:
        for text in (
            request_copy(doc),
            nudge_copy(doc, DocState.NUDGED_1),
            nudge_copy(doc, DocState.NUDGED_2),
        ):
            assert forbidden.search(text) is None, text
