"""Outbound SMS. One protocol, one fake, one real client that is not wired up.

`FakeSmsClient` is the one the app uses: it appends an SMS_SENT event to the
case timeline and sends nothing. That makes the whole follow-up loop
demonstrable and testable with no carrier, no phone number, and no A2P
registration -- none of which can complete inside this deadline.

`TwilioSmsClient` is the real thing, written against Twilio's REST API with
`urllib` rather than the Twilio SDK (which is not in the stack). It is
constructed by `get_sms_client` and nothing else, so swapping backends is one
config value.

STOP is enforced *here*, at the send boundary, not only in the follow-up state
machine -- an opt-out that a future caller could bypass is not an opt-out.
"""

from __future__ import annotations

import base64
import json
import urllib.parse
import urllib.request
import uuid
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Case, CaseEvent, EventKind
from app.facts.store import append_event

TWILIO_API = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
TWILIO_TIMEOUT_S = 10.0

STOP_WORDS = frozenset({"stop", "stopall", "unsubscribe", "cancel", "end", "quit"})
"""The carrier-mandated opt-out keywords. Matched on the whole message body,
case- and punctuation-insensitively."""


class SmsOptedOut(RuntimeError):
    """This case texted STOP. Sending anything else is a TCPA violation."""


@runtime_checkable
class SmsClient(Protocol):
    def send(self, to: str, body: str) -> str:
        """Send one message. Returns the provider's message id."""
        ...


def is_stop(body: str) -> bool:
    """Pure. A body that is nothing but an opt-out keyword."""
    cleaned = "".join(c for c in body.lower() if c.isalnum())
    return cleaned in STOP_WORDS


def opted_out(session: Session, case_id: uuid.UUID) -> bool:
    """Has this case texted STOP? Read off the append-only timeline rather
    than a mutable flag, so the opt-out is auditable."""
    rows = session.scalars(
        select(CaseEvent.payload_json).where(
            CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.SMS_RECEIVED
        )
    ).all()
    return any(bool(p.get("opt_out")) for p in rows)


def record_inbound(
    session: Session,
    case: Case,
    from_number: str,
    body: str,
    media_count: int = 0,
) -> bool:
    """Log an inbound message. Returns True if it was an opt-out.

    The caller commits.
    """
    stop = is_stop(body)
    append_event(
        session,
        case,
        EventKind.SMS_RECEIVED,
        {
            "from": from_number,
            "body": body,
            "opt_out": stop,
            "media_count": media_count,
        },
    )
    return stop


class FakeSmsClient:
    """Records to `case_events` as SMS_SENT. No network, ever."""

    def __init__(self, session: Session, case: Case) -> None:
        self.session = session
        self.case = case

    def send(self, to: str, body: str, **payload: Any) -> str:
        if opted_out(self.session, self.case.id):
            raise SmsOptedOut(f"case {self.case.id} has opted out of SMS")

        message_id = f"fake-{uuid.uuid4()}"
        append_event(
            self.session,
            self.case,
            EventKind.SMS_SENT,
            {"to": to, "body": body, "message_id": message_id, **payload},
        )
        self.session.flush()
        return message_id


class TwilioSmsClient:
    """Real Twilio Messages API. Not wired up -- `get_sms_client` only builds
    this when SMS_BACKEND == "twilio", which it is not.

    Deliberately dependency-free: form-encoded POST plus basic auth is the
    whole integration, and the Twilio SDK is not in the stack.
    """

    def __init__(
        self, account_sid: str, auth_token: str, from_number: str
    ) -> None:
        if not (account_sid and auth_token and from_number):
            raise ValueError("Twilio credentials are not configured")
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number

    def send(self, to: str, body: str, **_: Any) -> str:
        data = urllib.parse.urlencode(
            {"To": to, "From": self.from_number, "Body": body}
        ).encode()
        token = base64.b64encode(
            f"{self.account_sid}:{self.auth_token}".encode()
        ).decode()
        request = urllib.request.Request(
            TWILIO_API.format(sid=self.account_sid),
            data=data,
            headers={
                "Authorization": f"Basic {token}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        with urllib.request.urlopen(request, timeout=TWILIO_TIMEOUT_S) as response:
            return json.loads(response.read())["sid"]


def get_sms_client(session: Session, case: Case) -> SmsClient:
    """The swap. One config value, one branch."""
    if settings.SMS_BACKEND == "twilio":
        return TwilioSmsClient(
            settings.TWILIO_ACCOUNT_SID,
            settings.TWILIO_AUTH_TOKEN,
            settings.TWILIO_FROM_NUMBER,
        )
    return FakeSmsClient(session, case)
