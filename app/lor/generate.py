"""Letter of Representation: resolved facts -> HTML -> PDF.

Three rules hold this module together, and each one is a hard refusal rather
than a warning:

1. **The gate is here, not in the UI.** `generate_lor` looks up a granted
   `SEND_LOR` approval itself. A route that forgets to check, an outbox worker,
   a test, the agent loop -- none of them can produce a letter without one.
2. **A letter with blanks in it is worse than no letter.** If a required fact is
   missing the call raises `MissingFacts` carrying the exact keys, so the UI can
   say what to go and get. It never renders "Date of Loss: None".
3. **Nothing internal goes in the envelope.** The score, the tier and the
   settlement range are triage-only. The template has no access to them.

The claim number is deliberately *not* required. An LOR is frequently the first
contact with the insurer and is what opens the claim -- the adjuster assigns the
number on receipt. Blocking on it would block the most common real case.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from sqlalchemy import select
from sqlalchemy.orm import Session
from xhtml2pdf import pisa

from app.config import settings
from app.db.models import (
    Approval,
    ApprovalAction,
    Case,
    CaseEvent,
    CaseStatus,
    EventKind,
)
from app.facts.keys import FactKey
from app.facts.resolver import resolve
from app.facts.store import append_event

log = logging.getLogger(__name__)

_TEMPLATES = Path(__file__).parent / "templates"

# What the letter cannot be written without. Everything else on the page either
# has a defensible default or is genuinely optional.
#
# `client_name` is not a FactKey -- the caller's name lives on `cases`, not in
# the fact store -- so it travels as a plain string alongside the three keys.
CLIENT_NAME = "client_name"
REQUIRED_KEYS: tuple[FactKey, ...] = (
    FactKey.DATE_OF_LOSS,
    FactKey.DEFENDANT_INSURER,
    FactKey.INCIDENT_STATE,
)

# Payload marker on the timeline event. The download route finds the current
# letter by reading this back, so there is no `lor_path` column to drift.
LOR_GENERATED = "LOR_GENERATED"
LOR_REFUSED = "LOR_REFUSED"


class LorRefused(Exception):
    """Base for every reason a letter did not get written."""


class NotApproved(LorRefused):
    """No granted SEND_LOR approval on this case. The gate said no."""


class MissingFacts(LorRefused):
    """Required facts absent. Carries the list so the UI can name them."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(f"missing required facts: {', '.join(missing)}")


class RenderFailed(LorRefused):
    """xhtml2pdf could not turn the rendered HTML into a PDF."""


@dataclass(frozen=True, slots=True)
class LorResult:
    path: Path
    claim_number: str | None
    insurer: str


# --- pure helpers -------------------------------------------------------


def missing_for_lor(facts: dict[str, Any], client_name: str | None) -> list[str]:
    """Pure. Which required fields are absent, in a stable order."""
    missing = [] if (client_name or "").strip() else [CLIENT_NAME]
    missing += [
        k.value
        for k in REQUIRED_KEYS
        if facts.get(k.value) is None or str(facts.get(k.value)).strip() == ""
    ]
    return missing


def _long_date(value: Any) -> str:
    """"2025-03-12" -> "March 12, 2025". Anything unparseable passes through --
    a letter carrying the caller's own words beats one that says None.

    Day and year are assembled by hand because the no-pad directive is `%-d` on
    Linux and `%#d` on Windows, and this has to render the same on both.
    """
    try:
        parsed = date.fromisoformat(str(value))
    except ValueError:
        return str(value)
    return f"{parsed.strftime('%B')} {parsed.day}, {parsed.year}"


def letter_context(
    facts: dict[str, Any], client_name: str, today: date
) -> dict[str, Any]:
    """Pure. Everything the template is allowed to see.

    Note what is absent: score, tier, settlement range. The estimate is internal
    triage and this page goes to an insurer.
    """
    city = str(facts.get(FactKey.INCIDENT_CITY.value) or "").strip()
    state = str(facts.get(FactKey.INCIDENT_STATE.value) or "").strip().upper()
    claim = str(facts.get(FactKey.DEFENDANT_CLAIM_NUMBER.value) or "").strip()

    return {
        "firm": {
            "name": settings.FIRM_NAME,
            "tagline": settings.FIRM_TAGLINE,
            "street": settings.FIRM_STREET,
            "city_state_zip": settings.FIRM_CITY_STATE_ZIP,
            "phone": settings.FIRM_PHONE,
            "fax": settings.FIRM_FAX,
            "email": settings.FIRM_EMAIL,
            "attorney": settings.FIRM_ATTORNEY,
            "attorney_title": settings.FIRM_ATTORNEY_TITLE,
        },
        "letter_date": _long_date(today.isoformat()),
        "client_name": client_name.strip(),
        "insurer": str(facts[FactKey.DEFENDANT_INSURER.value]).strip(),
        "claim_number": claim or None,
        "date_of_loss": _long_date(facts[FactKey.DATE_OF_LOSS.value]),
        "location": f"{city}, {state}" if city else state,
    }


def render_html(context: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    return env.get_template("lor.html.j2").render(**context)


def write_pdf(html: str, path: Path) -> Path:
    """HTML -> PDF on disk.

    ponytail: xhtml2pdf rather than a headless browser. It is pure Python, so
    there is no GTK/Pango stack to install on the host -- which is exactly the
    thing that broke first. The cost is a narrow CSS subset; see the note at the
    top of the template.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        status = pisa.CreatePDF(html, dest=fh, encoding="utf-8")
    if status.err:
        path.unlink(missing_ok=True)
        raise RenderFailed(f"xhtml2pdf reported {status.err} error(s)")
    return path


# --- the gate -----------------------------------------------------------


def lor_approved(session: Session, case_id: uuid.UUID) -> bool:
    """True only if a human granted SEND_LOR on this case."""
    return (
        session.scalars(
            select(Approval).where(
                Approval.case_id == case_id,
                Approval.action == ApprovalAction.SEND_LOR,
                Approval.granted.is_(True),
            )
        ).first()
        is not None
    )


def latest_lor(session: Session, case_id: uuid.UUID) -> Path | None:
    """The most recently generated letter, read back off the timeline."""
    for event in session.scalars(
        select(CaseEvent)
        .where(CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.HUMAN_ACTION)
        .order_by(CaseEvent.seq.desc())
    ):
        payload = event.payload_json or {}
        if payload.get("action") == LOR_GENERATED and payload.get("path"):
            path = Path(str(payload["path"]))
            return path if path.exists() else None
    return None


# --- the one entry point ------------------------------------------------


def generate_lor(session: Session, case: Case, today: date | None = None) -> LorResult:
    """Write the letter for `case`, move it to LOR_SENT, and commit.

    Raises `NotApproved` if no human granted the gate, `MissingFacts` if the
    letter would have blanks in it. Neither leaves a partial letter or a moved
    status behind.
    """
    if not lor_approved(session, case.id):
        raise NotApproved(f"no granted SEND_LOR approval on case {case.id}")

    facts = {k.value: f.value for k, f in resolve(session, case.id).items()}
    missing = missing_for_lor(facts, case.caller_name)
    if missing:
        append_event(
            session,
            case,
            EventKind.HUMAN_ACTION,
            {"action": LOR_REFUSED, "missing": missing},
        )
        session.commit()
        raise MissingFacts(missing)

    context = letter_context(facts, case.caller_name or "", today or date.today())
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = write_pdf(
        render_html(context),
        # Never overwrite a previous letter: the old one may already be in the
        # post. A new grant writes a new file.
        Path(settings.DOCUMENTS_DIR) / str(case.id) / f"lor-{stamp}-{uuid.uuid4().hex[:8]}.pdf",
    )

    append_event(
        session,
        case,
        EventKind.HUMAN_ACTION,
        {
            "action": LOR_GENERATED,
            "path": str(path),
            "insurer": context["insurer"],
            "claim_number": context["claim_number"],
        },
    )
    previous = case.status
    case.status = CaseStatus.LOR_SENT
    append_event(
        session,
        case,
        EventKind.STATUS_CHANGED,
        {"from": previous.value, "to": case.status.value},
    )
    session.commit()

    log.info("case %s: LOR written to %s", case.id, path)
    return LorResult(
        path=path, claim_number=context["claim_number"], insurer=context["insurer"]
    )
