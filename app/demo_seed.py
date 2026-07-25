"""Demo data for the command centre: a provider network and five cases.

    python -m app.demo_seed

Without this there is nothing to look at unless you have an API key and the
patience to talk to the agent five times. Each case earns its place by being
the only one that shows a particular behaviour:

    A  Whitfield   surgery case worth more than the policy -- the cap binds
    B  Delgado     two live fact conflicts, voice against the police report
    B  Salinas     97-day treatment gap eating the multiplier
    D  Hobbs       injured, not treating -- the provider-match trigger
    D  Raman       ethics hard stop: already represented

Nothing here is a hand-set tier. Every score, range and outcome on the screen
is `domain.triage` reading these facts; the seed only supplies facts.

Trimmed from eight: an unclear-liability slip-and-fall (the only tier C) and
an expired-SOL hard stop came out, because neither showed anything the five
above do not. Both paths are still exercised by `evals/personas` --
`05_slip_no_treatment` and `04_sol_expired`.

Additive and skippable: re-running adds nothing if the demo cases are already
there, and it never deletes.

ponytail: fixed dates rather than offsets, so two runs a week apart show the
same SOL runway and the same screenshots. The cost is that the runway shortens
as real time passes -- see `tests/test_demo_seed.py`, which pins a date.
"""

from __future__ import annotations

import uuid
from datetime import date
from itertools import cycle
from typing import Any

from sqlalchemy import func, select

from app.config import settings
from app.db.models import (
    Case,
    CaseStatus,
    CaseType,
    Document,
    DocType,
    EventKind,
    FactSource,
    Provider,
    Tenant,
)
from app.db.session import SessionLocal, tenant_session
from app.facts.keys import FactKey as K
from app.facts.store import append_event, write_fact

VOICE = FactSource.VOICE_TOOL_CALL
DOC = FactSource.DOCUMENT_EXTRACTION
HUMAN = FactSource.HUMAN_VERIFIED

_SPECIALTIES = ("Chiropractic", "Orthopaedics", "Physical Therapy", "Pain Management",
                "Neurology", "Imaging")
_CITIES = (
    ("Los Angeles", "CA", 34.05, -118.24), ("San Diego", "CA", 32.72, -117.16),
    ("Houston", "TX", 29.76, -95.37), ("Dallas", "TX", 32.78, -96.80),
    ("Brooklyn", "NY", 40.68, -73.94), ("Buffalo", "NY", 42.89, -78.88),
    ("Miami", "FL", 25.76, -80.19), ("Tampa", "FL", 27.95, -82.46),
    ("Chicago", "IL", 41.88, -87.63), ("Peoria", "IL", 40.69, -89.59),
)
_STEMS = ("Meridian", "Crossroads", "Lakeshore", "Cedar Park", "Beacon", "Halcyon",
          "Ridgeway", "Sunrise", "Ironwood", "Northgate")


def seed_providers(session: Any) -> int:
    """Thirty fake clinics, two-thirds of them taking letters of protection."""
    if session.scalar(select(func.count()).select_from(Provider)):
        return 0

    specialties = cycle(_SPECIALTIES)
    rows = []
    for i, stem in enumerate(_STEMS):
        # Rotate the city window per stem so all five states get clinics.
        window = [_CITIES[(i + j) % len(_CITIES)] for j in range(3)]
        for city, state, lat, lng in window:
            spec = next(specialties)
            rows.append(
                Provider(
                    name=f"{stem} {spec if spec != 'Imaging' else 'Imaging Center'}",
                    specialty=spec,
                    city=city,
                    state=state,
                    lat=lat,
                    lng=lng,
                    # Every third clinic wants paying up front. That constraint
                    # is exactly what provider matching exists to route around.
                    accepts_lop=(len(rows) % 3 != 0),
                )
            )
    session.add_all(rows)
    session.commit()
    return len(rows)


# (key, value, confidence, source, source_ref)
Fact = tuple[K, Any, float, FactSource, str | None]

_CASES: tuple[dict[str, Any], ...] = (
    {
        "name": "Maria Delgado",
        "phone": "+13105550142",
        "type": CaseType.MVA,
        "status": CaseStatus.QUALIFIED,
        # Two live disagreements. The date one is the demo: the caller
        # remembered the 12th, the police report says the 14th.
        "facts": [
            (K.DATE_OF_LOSS, "2025-03-12", 0.80, VOICE, "turn 3"),
            (K.DATE_OF_LOSS, "2025-03-14", 0.95, DOC, "police_report.pdf p1"),
            (K.INCIDENT_STATE, "CA", 0.95, VOICE, "turn 3"),
            (K.INCIDENT_CITY, "Los Angeles", 0.9, VOICE, "turn 3"),
            (K.CASE_TYPE, "MVA", 0.95, VOICE, "turn 2"),
            (K.AT_FAULT_PARTY, "OTHER_PARTY", 0.9, VOICE, "turn 4"),
            (K.LIABILITY_CLARITY, "CLEAR", 0.85, VOICE, "turn 4"),
            (K.POLICE_REPORT_FILED, True, 0.95, VOICE, "turn 4"),
            (K.INDEPENDENT_WITNESSES, True, 0.7, VOICE, "turn 5"),
            (K.BODY_PARTS_INJURED, ["neck", "lower back"], 0.9, VOICE, "turn 6"),
            (K.ER_VISITED, True, 0.95, VOICE, "turn 6"),
            (K.IMAGING_DONE, True, 0.9, VOICE, "turn 7"),
            (K.SURGERY_RECOMMENDED, False, 0.8, VOICE, "turn 7"),
            (K.CURRENTLY_TREATING, True, 0.9, VOICE, "turn 8"),
            (K.MEDICAL_SPECIALS_TO_DATE, 14200, 0.75, VOICE, "turn 8"),
            (K.LOST_WAGES, 3200, 0.7, VOICE, "turn 9"),
            (K.EMPLOYMENT_STATUS, "employed", 0.9, VOICE, "turn 9"),
            (K.DEFENDANT_INSURER, "Pacific Mutual", 0.85, DOC, "insurance_card.jpg"),
            (K.DEFENDANT_POLICY_LIMITS, 50000, 0.55, VOICE, "turn 10"),
            (K.DEFENDANT_POLICY_LIMITS, 25000, 0.92, DOC, "insurance_card.jpg"),
            (K.CLAIMANT_HAS_UM_UIM, True, 0.8, VOICE, "turn 10"),
            (K.UM_UIM_LIMITS, 50000, 0.7, VOICE, "turn 10"),
            (K.ALREADY_REPRESENTED, False, 0.95, VOICE, "turn 1"),
            (K.BEST_CALLBACK_TIME, "weekday mornings", 0.9, VOICE, "turn 11"),
            (K.PREFERRED_LANGUAGE, "en", 0.9, VOICE, "turn 1"),
        ],
        "docs": [DocType.POLICE_REPORT, DocType.INSURANCE_CARD],
        "turns": [
            ("assistant", "Hi, this is the intake assistant for Harbor & Vance. I'm an AI "
                          "assistant, not an attorney. This call is recorded for quality "
                          "and accuracy -- is that alright?"),
            ("user", "Yeah that's fine."),
            ("assistant", "Thank you. Are you currently represented by another attorney "
                          "for this accident?"),
            ("user", "No, nobody. I got rear-ended back in March, March 12th I think, on "
                     "the 405 in LA."),
            ("assistant", "I'm sorry that happened. Was the other driver cited?"),
            ("user", "Yeah, the officer wrote him up. There was a guy behind us who saw "
                     "the whole thing."),
            ("assistant", "That helps. Where are you hurting?"),
            ("user", "Neck and lower back. I went to the ER that night, they did X-rays "
                     "and an MRI later. I'm still going to the chiropractor twice a week."),
            ("assistant", "How much have the bills come to so far?"),
            ("user", "Around fourteen thousand. I also missed about three weeks of work, "
                     "maybe thirty-two hundred dollars."),
        ],
    },
    {
        "name": "Darnell Hobbs",
        "phone": "+17135550118",
        "type": CaseType.MVA,
        "status": CaseStatus.SCREENING,
        # Injured, not treating, no health insurance, deadline closing. This is
        # the case the provider-match panel exists for.
        "facts": [
            (K.DATE_OF_LOSS, "2024-09-20", 0.9, VOICE, "turn 2"),
            (K.INCIDENT_STATE, "TX", 0.95, VOICE, "turn 2"),
            (K.INCIDENT_CITY, "Houston", 0.9, VOICE, "turn 2"),
            (K.CASE_TYPE, "MVA", 0.9, VOICE, "turn 2"),
            (K.AT_FAULT_PARTY, "OTHER_PARTY", 0.8, VOICE, "turn 3"),
            (K.LIABILITY_CLARITY, "UNCLEAR", 0.6, VOICE, "turn 3"),
            (K.POLICE_REPORT_FILED, False, 0.9, VOICE, "turn 3"),
            (K.BODY_PARTS_INJURED, ["right shoulder"], 0.85, VOICE, "turn 4"),
            (K.ER_VISITED, False, 0.9, VOICE, "turn 4"),
            (K.IMAGING_DONE, False, 0.85, VOICE, "turn 4"),
            (K.CURRENTLY_TREATING, False, 0.9, VOICE, "turn 5"),
            (K.HAS_HEALTH_INSURANCE, False, 0.9, VOICE, "turn 5"),
            (K.MEDICAL_SPECIALS_TO_DATE, 900, 0.7, VOICE, "turn 5"),
            (K.ALREADY_REPRESENTED, False, 0.95, VOICE, "turn 1"),
            (K.BEST_CALLBACK_TIME, "after 6pm", 0.85, VOICE, "turn 6"),
        ],
        "docs": [],
        "turns": [
            ("assistant", "Hi, this is the intake assistant for Harbor & Vance. I'm an AI "
                          "assistant, not an attorney. This call is recorded -- is that "
                          "alright?"),
            ("user", "Sure. I got hit back in September of last year and I've been "
                     "putting off dealing with it."),
            ("assistant", "Are you getting treatment for the shoulder?"),
            ("user", "No. I don't have insurance so I've just been dealing with it."),
        ],
    },
    {
        "name": "Priya Raman",
        "phone": "+17185550163",
        "type": CaseType.SLIP_AND_FALL,
        "status": CaseStatus.SCREENING,
        # Ethics hard stop. The call ends here and a human sees why.
        "facts": [
            (K.DATE_OF_LOSS, "2025-11-01", 0.9, VOICE, "turn 2"),
            (K.INCIDENT_STATE, "NY", 0.9, VOICE, "turn 2"),
            (K.CASE_TYPE, "SLIP_AND_FALL", 0.9, VOICE, "turn 2"),
            (K.ALREADY_REPRESENTED, True, 0.95, VOICE, "turn 3"),
            (K.PRIOR_ATTORNEY_NAME, "Okonkwo & Reyes", 0.85, VOICE, "turn 3"),
            (K.BODY_PARTS_INJURED, ["left wrist"], 0.8, VOICE, "turn 2"),
            (K.AT_FAULT_PARTY, "OTHER_PARTY", 0.7, VOICE, "turn 2"),
        ],
        "docs": [],
        "turns": [
            ("assistant", "Hi, this is the intake assistant for Harbor & Vance. I'm an AI "
                          "assistant, not an attorney. This call is recorded -- alright?"),
            ("user", "Yes. I slipped at a grocery store in November and broke my wrist. "
                     "My lawyer isn't returning my calls so I'm shopping around."),
            ("assistant", "I appreciate you telling me. Because you already have an "
                          "attorney on this matter I'm not able to ask you anything "
                          "further about it -- that's an ethics rule, not a brush-off. "
                          "If you end that representation, please call us back."),
        ],
    },
    {
        "name": "Angela Whitfield",
        "phone": "+12145550196",
        "type": CaseType.MVA,
        "status": CaseStatus.QUALIFIED,
        # The top of the queue, and the policy-limits lesson in one case.
        # Commercial defendant, fusion recommended, and the medicine alone
        # prices the claim well north of what is collectable -- so the estimate
        # collapses onto the $250k policy plus the $100k UM layer underneath
        # it. The case still ranks A: it is worth an attorney today. What the
        # cap changes is the number, not the urgency, and a queue that hides
        # that difference is the classic modelling error.
        "facts": [
            (K.DATE_OF_LOSS, "2026-05-02", 0.95, VOICE, "turn 2"),
            (K.INCIDENT_STATE, "TX", 0.95, VOICE, "turn 2"),
            (K.INCIDENT_CITY, "Dallas", 0.9, VOICE, "turn 2"),
            (K.CASE_TYPE, "MVA", 0.95, VOICE, "turn 2"),
            (K.AT_FAULT_PARTY, "OTHER_PARTY", 0.95, VOICE, "turn 3"),
            (K.LIABILITY_CLARITY, "CLEAR", 0.9, VOICE, "turn 3"),
            (K.POLICE_REPORT_FILED, True, 0.95, VOICE, "turn 3"),
            (K.INDEPENDENT_WITNESSES, True, 0.85, VOICE, "turn 3"),
            (K.CITED_BY_POLICE, False, 0.9, DOC, "police_report.pdf p2"),
            (K.BODY_PARTS_INJURED, ["lower back", "left shoulder"], 0.9, VOICE, "turn 4"),
            (K.AMBULANCE_TAKEN, True, 0.95, VOICE, "turn 4"),
            (K.ER_VISITED, True, 0.95, VOICE, "turn 4"),
            (K.IMAGING_DONE, True, 0.9, VOICE, "turn 5"),
            (K.SURGERY_RECOMMENDED, True, 0.85, VOICE, "turn 5"),
            (K.CURRENTLY_TREATING, True, 0.9, VOICE, "turn 5"),
            (K.TREATING_PROVIDER, "Northgate Orthopaedics", 0.85, VOICE, "turn 5"),
            (K.MEDICAL_SPECIALS_TO_DATE, 48200, 0.75, VOICE, "turn 6"),
            (K.PROJECTED_TREATMENT_COST, 35000, 0.6, VOICE, "turn 6"),
            (K.LOST_WAGES, 11800, 0.7, VOICE, "turn 7"),
            (K.EMPLOYMENT_STATUS, "employed", 0.9, VOICE, "turn 7"),
            (K.DEFENDANT_COMMERCIAL, True, 0.95, VOICE, "turn 8"),
            (K.DEFENDANT_INSURER, "Continental Freight Casualty", 0.9, DOC,
             "police_report.pdf p1"),
            (K.DEFENDANT_POLICY_LIMITS, 250_000, 0.6, VOICE, "turn 8"),
            (K.CLAIMANT_HAS_UM_UIM, True, 0.8, VOICE, "turn 8"),
            (K.UM_UIM_LIMITS, 100000, 0.7, VOICE, "turn 8"),
            (K.ALREADY_REPRESENTED, False, 0.95, VOICE, "turn 1"),
            (K.BEST_CALLBACK_TIME, "weekday afternoons", 0.9, VOICE, "turn 9"),
            (K.PREFERRED_LANGUAGE, "en", 0.9, VOICE, "turn 1"),
        ],
        "docs": [DocType.POLICE_REPORT],
        "turns": [
            ("assistant", "Hi, this is the intake assistant for Harbor & Vance. I'm an AI "
                          "assistant, not an attorney. This call is recorded for quality "
                          "and accuracy -- is that alright?"),
            ("user", "Yes. A box truck ran a red light and hit my driver's side in "
                     "Dallas, back on May 2nd."),
            ("assistant", "That sounds frightening. Did police come out?"),
            ("user", "They did, and they ticketed the driver. It was a company truck, "
                     "had the name on the door."),
            ("assistant", "Were you taken from the scene by ambulance?"),
            ("user", "Yeah, straight to the ER. Lower back and my left shoulder. The "
                     "surgeon says I'll need a fusion."),
        ],
    },
    {
        "name": "Hector Salinas",
        "phone": "+18135550171",
        "type": CaseType.MVA,
        "status": CaseStatus.TREATING,
        # The treatment gap. He stopped for three months when the copays got
        # heavy and restarted -- the carrier will argue the injury resolved in
        # between, and the multiplier takes a 35% haircut for it.
        "facts": [
            (K.DATE_OF_LOSS, "2025-08-11", 0.9, VOICE, "turn 2"),
            (K.INCIDENT_STATE, "FL", 0.95, VOICE, "turn 2"),
            (K.INCIDENT_CITY, "Tampa", 0.9, VOICE, "turn 2"),
            (K.CASE_TYPE, "MVA", 0.95, VOICE, "turn 2"),
            (K.AT_FAULT_PARTY, "OTHER_PARTY", 0.9, VOICE, "turn 3"),
            (K.LIABILITY_CLARITY, "CLEAR", 0.85, VOICE, "turn 3"),
            (K.POLICE_REPORT_FILED, True, 0.9, VOICE, "turn 3"),
            (K.BODY_PARTS_INJURED, ["neck", "right hand"], 0.9, VOICE, "turn 4"),
            (K.ER_VISITED, True, 0.9, VOICE, "turn 4"),
            (K.IMAGING_DONE, True, 0.9, VOICE, "turn 4"),
            (K.SURGERY_RECOMMENDED, False, 0.8, VOICE, "turn 4"),
            (K.CURRENTLY_TREATING, True, 0.9, VOICE, "turn 5"),
            (K.TREATING_PROVIDER, "Sunrise Physical Therapy", 0.85, VOICE, "turn 5"),
            (K.FIRST_TREATMENT_DATE, "2025-08-14", 0.85, VOICE, "turn 5"),
            (K.LAST_TREATMENT_DATE, "2026-07-06", 0.9, VOICE, "turn 5"),
            # Derived from the dates the caller gave, not asked for directly.
            (K.TREATMENT_GAP_DAYS, 97, 0.8, VOICE, "turn 6"),
            (K.HAS_HEALTH_INSURANCE, True, 0.9, VOICE, "turn 6"),
            (K.MEDICAL_SPECIALS_TO_DATE, 12800, 0.75, VOICE, "turn 6"),
            (K.LOST_WAGES, 2400, 0.65, VOICE, "turn 7"),
            (K.EMPLOYMENT_STATUS, "self_employed", 0.9, VOICE, "turn 7"),
            (K.DEFENDANT_INSURER, "Gulfstream Mutual", 0.85, VOICE, "turn 8"),
            (K.DEFENDANT_POLICY_LIMITS, 50000, 0.6, VOICE, "turn 8"),
            (K.CLAIMANT_HAS_UM_UIM, False, 0.8, VOICE, "turn 8"),
            (K.ALREADY_REPRESENTED, False, 0.95, VOICE, "turn 1"),
            (K.BEST_CALLBACK_TIME, "after 5pm", 0.85, VOICE, "turn 9"),
            (K.PREFERRED_LANGUAGE, "en", 0.9, VOICE, "turn 1"),
        ],
        "docs": [DocType.MEDICAL_RECORD],
        "turns": [
            ("assistant", "Hi, this is the intake assistant for Harbor & Vance. I'm an AI "
                          "assistant, not an attorney. This call is recorded -- alright?"),
            ("user", "Sure. Rear-ended in Tampa last August. Neck and my right hand."),
            ("assistant", "Has there been any stretch since the accident where you "
                          "stopped going to treatment?"),
            ("user", "Yeah -- the copays got to be too much around November, so I "
                     "skipped until about February. I'm back at physio now."),
        ],
    },
)


def seed_cases(session: Any, tenant_id: uuid.UUID) -> list[uuid.UUID]:
    created: list[uuid.UUID] = []
    for spec in _CASES:
        existing = session.scalar(
            select(Case).where(Case.caller_name == spec["name"])
        )
        if existing is not None:
            continue

        case = Case(
            tenant_id=tenant_id,
            status=spec["status"],
            case_type=spec["type"],
            caller_name=spec["name"],
            caller_phone=spec["phone"],
        )
        session.add(case)
        session.flush()

        for role, text in spec["turns"]:
            append_event(session, case, EventKind.TURN, {"role": role, "text": text})
        for key, value, confidence, source, ref in spec["facts"]:
            write_fact(session, case.id, key, value, confidence, source, ref)
        for doc_type in spec["docs"]:
            session.add(
                Document(
                    tenant_id=tenant_id,
                    case_id=case.id,
                    doc_type=doc_type,
                    storage_path=f"demo/{case.id}/{doc_type.value.lower()}.pdf",
                    received_via="sms",
                    classified_confidence=0.93,
                )
            )
        session.commit()
        created.append(case.id)
    return created


def main() -> None:
    tenant_id = uuid.UUID(settings.DEFAULT_TENANT_ID)
    # Tenants sit outside RLS, so the tenant row goes in on a plain session.
    with SessionLocal() as plain:
        if plain.get(Tenant, tenant_id) is None:
            plain.add(Tenant(id=tenant_id, name="Harbor & Vance"))
        providers = seed_providers(plain)

    with tenant_session(str(tenant_id)) as session:
        cases = seed_cases(session, tenant_id)

    print(f"providers seeded: {providers}")
    print(f"cases seeded: {len(cases)}")
    for case_id in cases:
        print(f"  http://localhost:8000/cases/{case_id}")
    if not cases:
        print("  (demo cases already present -- nothing to do)")
    print(f"queue: http://localhost:8000/cases   (today is {date.today()})")


if __name__ == "__main__":
    main()
