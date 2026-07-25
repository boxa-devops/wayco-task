"""The vocabulary the agent uses to put facts into the system.

Each tool is small and single-purpose, and it is called *during* the
conversation, the moment the caller says the thing. There is deliberately no
"extract everything from the transcript" tool -- that design is what makes a
fact traceable to the turn that produced it.

Every fact written here carries source=VOICE_TOOL_CALL and the confidence the
model supplied for that specific call.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.models import Case, FactSource
from app.facts.keys import FactKey
from app.facts.store import write_fact


class UnknownTool(ValueError):
    """The model named a tool that does not exist."""


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """What the loop needs to know once a tool has run.

    `summary` goes back to the model as the tool_result; the flags are for the
    loop and, later, the review UI. Note what is *not* here: no score, no
    dollar figure, no qualification decision. Those are deterministic Python.
    """

    summary: str
    disqualifier: str | None = None
    transfer_requested: bool = False
    is_error: bool = False


class IntakeTool(BaseModel):
    """Base for every tool the intake agent can call."""

    model_config = ConfigDict(extra="forbid")

    name: ClassVar[str]

    def run(self, session: Session, case: Case) -> ToolOutcome:
        raise NotImplementedError


class FactTool(IntakeTool):
    """A tool whose whole job is appending facts.

    `fact_keys` maps a field name to the FactKey it lands under. A field left
    unset is an unknown, and an unknown is not a fact -- it is skipped, not
    written as null.
    """

    fact_keys: ClassVar[dict[str, FactKey]] = {}

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How sure you are of the values in THIS call. Use 0.9 or above only "
            "when the caller stated it plainly; 0.5-0.7 when they hedged or you "
            "converted something vague. The resolver uses this to settle "
            "conflicts between sources."
        ),
    )

    def facts(self) -> list[tuple[FactKey, Any]]:
        """The fields the caller actually answered, paired with their keys."""
        return [
            (key, value)
            for field, key in self.fact_keys.items()
            if (value := getattr(self, field)) is not None
        ]

    def run(self, session: Session, case: Case) -> ToolOutcome:
        recorded = self.facts()
        for key, value in recorded:
            write_fact(
                session,
                case.id,
                key,
                value,
                self.confidence,
                FactSource.VOICE_TOOL_CALL,
                source_ref=self.name,
            )
        if not recorded:
            return ToolOutcome(
                summary="Nothing recorded -- every field was empty.",
                is_error=True,
            )
        return ToolOutcome(
            summary="Recorded: " + ", ".join(key.value for key, _ in recorded) + "."
        )


# --- the four pillars, one tool per cluster ----------------------------


class RecordIncident(FactTool):
    """Record what happened and where. Call this as soon as you have the
    accident date or the location -- do not wait for the whole picture."""

    name = "record_incident"
    fact_keys = {
        "date_of_loss": FactKey.DATE_OF_LOSS,
        "state": FactKey.INCIDENT_STATE,
        "city": FactKey.INCIDENT_CITY,
        "case_type": FactKey.CASE_TYPE,
        "police_report_filed": FactKey.POLICE_REPORT_FILED,
    }

    date_of_loss: date | None = Field(
        None,
        description=(
            "The accident date as YYYY-MM-DD. Convert relative dates against "
            "today before sending, and drop your confidence if the caller was "
            "vague. This starts the filing-deadline clock, so accuracy matters."
        ),
    )
    state: str | None = Field(
        None,
        min_length=2,
        max_length=2,
        description="Two-letter state code where the accident happened, e.g. TX.",
    )
    city: str | None = Field(None, description="City where the accident happened.")
    case_type: (
        Literal["MVA", "SLIP_AND_FALL", "PREMISES", "DOG_BITE", "OTHER"] | None
    ) = Field(None, description="MVA is any motor vehicle accident.")
    police_report_filed: bool | None = Field(
        None, description="Did police come out or take a report?"
    )


class RecordLiability(FactTool):
    """Record who is at fault and how provable it is."""

    name = "record_liability"
    fact_keys = {
        "at_fault_party": FactKey.AT_FAULT_PARTY,
        "liability_clarity": FactKey.LIABILITY_CLARITY,
        "claimant_fault_pct": FactKey.CLAIMANT_FAULT_PCT,
        "independent_witnesses": FactKey.INDEPENDENT_WITNESSES,
    }

    at_fault_party: Literal["OTHER_PARTY", "CALLER", "SHARED", "UNKNOWN"] | None = (
        Field(
            None,
            description=(
                "Who caused it. CALLER means the person on the phone was at "
                "fault -- if so, also call flag_disqualifier."
            ),
        )
    )
    liability_clarity: Literal["CLEAR", "DISPUTED", "UNCLEAR"] | None = Field(
        None,
        description=(
            "CLEAR when the other side admits it or was cited; DISPUTED when "
            "each side blames the other; UNCLEAR when nobody knows yet."
        ),
    )
    claimant_fault_pct: int | None = Field(
        None,
        ge=0,
        le=100,
        description="How much blame the caller accepts, 0-100. Their own fault reduces recovery.",
    )
    independent_witnesses: bool | None = Field(
        None,
        description="Anyone who saw it who is not a friend, relative, or passenger of the caller.",
    )


class RecordInjury(FactTool):
    """Record the injuries and the emergency care. Medical signal is the most
    valuable thing on this call -- record it the moment you hear it."""

    name = "record_injury"
    fact_keys = {
        "body_parts": FactKey.BODY_PARTS_INJURED,
        "ambulance_taken": FactKey.AMBULANCE_TAKEN,
        "er_visited": FactKey.ER_VISITED,
        "imaging_done": FactKey.IMAGING_DONE,
        "surgery_recommended": FactKey.SURGERY_RECOMMENDED,
        "prior_injury_same_body_part": FactKey.PRIOR_INJURY_SAME_BODY_PART,
    }

    body_parts: list[str] | None = Field(
        None,
        description="Plain words the caller used, e.g. ['neck', 'lower back', 'right knee'].",
    )
    ambulance_taken: bool | None = Field(
        None, description="Did an ambulance take them from the scene?"
    )
    er_visited: bool | None = Field(
        None, description="Emergency room or urgent care, at any point after the accident."
    )
    imaging_done: bool | None = Field(
        None, description="Any X-ray, MRI, or CT scan."
    )
    surgery_recommended: bool | None = Field(
        None, description="Has any provider recommended surgery? Not whether they had it."
    )
    prior_injury_same_body_part: bool | None = Field(
        None,
        description=(
            "Any earlier injury to the same body part. Insurers use this to "
            "argue the injury is pre-existing, so it is worth asking directly."
        ),
    )


class RecordTreatment(FactTool):
    """Record the treatment history. A caller who is injured but not treating
    is the highest-value thing intake can surface -- record it and find out why."""

    name = "record_treatment"
    fact_keys = {
        "currently_treating": FactKey.CURRENTLY_TREATING,
        "provider_name": FactKey.TREATING_PROVIDER,
        "first_treatment_date": FactKey.FIRST_TREATMENT_DATE,
        "last_treatment_date": FactKey.LAST_TREATMENT_DATE,
        "has_health_insurance": FactKey.HAS_HEALTH_INSURANCE,
    }

    currently_treating: bool | None = Field(
        None, description="Are they seeing anyone for these injuries right now?"
    )
    provider_name: str | None = Field(
        None, description="Clinic, chiropractor, or doctor they are treating with."
    )
    first_treatment_date: date | None = Field(
        None, description="YYYY-MM-DD of the first visit after the accident."
    )
    last_treatment_date: date | None = Field(
        None,
        description=(
            "YYYY-MM-DD of the most recent visit. The distance between this and "
            "today is what reveals a treatment gap."
        ),
    )
    has_health_insurance: bool | None = Field(
        None,
        description=(
            "Health insurance, not auto. No insurance is why uninjured-looking "
            "callers stop treating, and it is what triggers provider matching."
        ),
    )


class RecordCoverage(FactTool):
    """Record the insurance picture. Policy limits cap what the case can ever
    be worth, no matter how badly the caller is hurt."""

    name = "record_coverage"
    fact_keys = {
        "defendant_insurer": FactKey.DEFENDANT_INSURER,
        "defendant_claim_number": FactKey.DEFENDANT_CLAIM_NUMBER,
        "defendant_policy_limits": FactKey.DEFENDANT_POLICY_LIMITS,
        "claimant_has_um_uim": FactKey.CLAIMANT_HAS_UM_UIM,
        "defendant_commercial": FactKey.DEFENDANT_COMMERCIAL,
    }

    defendant_insurer: str | None = Field(
        None, description="The at-fault party's insurance company."
    )
    defendant_claim_number: str | None = Field(
        None,
        description=(
            "The other insurer's claim number, only if the caller volunteers "
            "that an adjuster has already contacted them and reads it out. "
            "Do not ask for it otherwise -- on most cases the number does not "
            "exist yet."
        ),
    )
    defendant_policy_limits: int | None = Field(
        None,
        ge=0,
        description="Their per-person bodily injury limit in whole dollars, if the caller knows it.",
    )
    claimant_has_um_uim: bool | None = Field(
        None,
        description=(
            "Uninsured/underinsured motorist coverage on the CALLER's own "
            "policy. This is the recovery path when the other side has thin "
            "coverage, so ask even when the other driver was insured."
        ),
    )
    defendant_commercial: bool | None = Field(
        None,
        description=(
            "Was the other vehicle a work truck, delivery van, rideshare, or "
            "company car? Commercial policies carry far higher limits."
        ),
    )


class RecordEmployment(FactTool):
    """Record work status and time missed."""

    name = "record_employment"
    fact_keys = {
        "employment_status": FactKey.EMPLOYMENT_STATUS,
        "lost_wages": FactKey.LOST_WAGES,
    }

    employment_status: (
        Literal["EMPLOYED", "SELF_EMPLOYED", "UNEMPLOYED", "RETIRED", "STUDENT"] | None
    ) = Field(None, description="Their work status at the time of the accident.")
    lost_wages: int | None = Field(
        None,
        ge=0,
        description="Wages lost so far in whole dollars, if the caller can estimate it.",
    )


# --- contact -----------------------------------------------------------


def normalize_phone(raw: str) -> str | None:
    """Digits to E.164, or None if it cannot be one.

    ponytail: US-only, because the SMS follow-ups are. A real one is the
    `phonenumbers` library, which is not in the stack.
    """
    digits = "".join(c for c in raw if c.isdigit())
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    if len(digits) == 10:
        return f"+1{digits}"
    return None


class RecordContact(FactTool):
    """Record who the caller is and how to reach them. Without a name and a
    mobile number nobody can text them for documents or put their name on a
    letter, so ask for both early and read the number back to confirm it."""

    name = "record_contact"
    fact_keys = {
        "full_name": FactKey.CLAIMANT_NAME,
        "phone": FactKey.CLAIMANT_PHONE,
    }

    full_name: str | None = Field(
        None, min_length=1, description="The caller's full name, as they say it."
    )
    phone: str | None = Field(
        None,
        min_length=1,
        description=(
            "Their mobile number, digits only or however they said it. This is "
            "the number document requests get texted to, so confirm it back."
        ),
    )

    def run(self, session: Session, case: Case) -> ToolOutcome:
        # Normalise before the fact write so the stored value and the column
        # cannot disagree.
        if self.phone is not None:
            normalized = normalize_phone(self.phone)
            if normalized is None:
                return ToolOutcome(
                    summary=(
                        f"Rejected: {self.phone!r} is not a 10-digit US number. "
                        "Ask the caller to repeat it and call this again."
                    ),
                    is_error=True,
                )
            self.phone = normalized

        outcome = super().run(session, case)
        # `cases.caller_name` / `caller_phone` are what SMS and the LOR read.
        # They are a projection of the facts, not a second source of truth.
        if self.full_name:
            case.caller_name = self.full_name.strip()
        if self.phone:
            case.caller_phone = self.phone
        return outcome


# --- escalation --------------------------------------------------------


class FlagDisqualifier(FactTool):
    """Flag a hard stop. Call this the MOMENT one appears, before asking
    anything else, then wind the call down politely. You are flagging for a
    human -- you are not rejecting the case."""

    name = "flag_disqualifier"

    reason: Literal[
        "ALREADY_REPRESENTED",
        "CALLER_AT_FAULT",
        "SOL_EXPIRED",
        "NO_INJURY",
        "OUT_OF_SCOPE_CASE_TYPE",
    ] = Field(
        ...,
        description=(
            "ALREADY_REPRESENTED: another attorney already has this matter -- "
            "stop the intake immediately, contacting a represented person is an "
            "ethics violation. CALLER_AT_FAULT: the caller caused it. "
            "SOL_EXPIRED: the accident looks older than the filing deadline; "
            "flag it and let a human check the math. NO_INJURY: property damage "
            "only. OUT_OF_SCOPE_CASE_TYPE: not a personal injury matter."
        ),
    )
    evidence_quote: str = Field(
        ...,
        min_length=1,
        description=(
            "The caller's own words that triggered this, quoted verbatim. A "
            "human reviews this, so do not paraphrase."
        ),
    )

    def run(self, session: Session, case: Case) -> ToolOutcome:
        # Only ALREADY_REPRESENTED has a FactKey. ponytail: the other four ride
        # the TOOL_CALL event the loop writes -- reason and quote are both in
        # its payload -- rather than growing the fact vocabulary. Give them
        # their own keys if domain.qualification ends up wanting resolve().
        if self.reason == "ALREADY_REPRESENTED":
            write_fact(
                session,
                case.id,
                FactKey.ALREADY_REPRESENTED,
                True,
                self.confidence,
                FactSource.VOICE_TOOL_CALL,
                source_ref=self.name,
            )
        return ToolOutcome(
            summary=(
                f"Flagged {self.reason} for human review. Stop asking intake "
                "questions. Thank them, tell them someone from the team will "
                "follow up, and close warmly."
            ),
            disqualifier=self.reason,
        )


class RequestHumanTransfer(IntakeTool):
    """Hand the call to a person. Use this when the caller asks for a human, is
    in crisis or distress, is hostile, or the situation is outside this script."""

    name = "request_human_transfer"

    reason: str = Field(
        ...,
        min_length=1,
        description="One sentence on why this needs a person, for whoever picks it up.",
    )

    def run(self, session: Session, case: Case) -> ToolOutcome:
        return ToolOutcome(
            summary=(
                "Transfer requested. Tell the caller you are getting someone "
                "from the team and stay with them."
            ),
            transfer_requested=True,
        )


TOOLS: tuple[type[IntakeTool], ...] = (
    RecordIncident,
    RecordLiability,
    RecordInjury,
    RecordTreatment,
    RecordCoverage,
    RecordEmployment,
    RecordContact,
    FlagDisqualifier,
    RequestHumanTransfer,
)

_BY_NAME: dict[str, type[IntakeTool]] = {t.name: t for t in TOOLS}


def _without_titles(node: Any) -> Any:
    """The same schema minus Pydantic's auto-generated `title` keys.

    Measured at 572 tokens across the nine schemas: `"title": "Date Of Loss"`
    on a field already named `date_of_loss` is the key restated in title case,
    and it is resent on every turn. Field `description`s stay -- those carry
    the intake rules and earn their 1,827 tokens. No tool model has a field
    named `title`, so dropping the key outright is safe.
    """
    if isinstance(node, dict):
        return {k: _without_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_without_titles(v) for v in node]
    return node


@lru_cache(maxsize=1)
def tool_schemas() -> list[dict[str, Any]]:
    """Anthropic tool definitions, generated from the Pydantic models so the
    schema the model sees and the schema we validate against cannot drift.

    Cached: `TOOLS` is a module constant, so this is the same nine
    `model_json_schema()` walks on every turn otherwise. No caller mutates the
    result -- the cache breakpoint goes on a message block, not on a tool.
    """
    schemas = []
    for tool in TOOLS:
        schema = tool.model_json_schema()
        schemas.append(
            {
                "name": tool.name,
                "description": schema.pop("description", ""),
                "input_schema": _without_titles(schema),
            }
        )
    return schemas


def dispatch(
    session: Session, case: Case, name: str, raw_input: dict[str, Any]
) -> ToolOutcome:
    """Validate one tool call and run it. Raises on a bad name or bad
    arguments; the loop turns that into an error tool_result so the model can
    correct itself rather than the call silently doing nothing."""
    tool_cls = _BY_NAME.get(name)
    if tool_cls is None:
        raise UnknownTool(f"no such tool: {name!r}")
    return tool_cls.model_validate(raw_input).run(session, case)
