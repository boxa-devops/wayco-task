from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select, text

from app.db.models import Case, CaseStatus, CaseType, Tenant
from app.db.session import APP_ROLE, SessionLocal, tenant_session

TENANT_A = uuid.UUID("11111111-1111-1111-1111-111111111111")
TENANT_B = uuid.UUID("22222222-2222-2222-2222-222222222222")


@pytest.fixture()
def two_tenants() -> None:
    """Tenants live outside RLS, so seed them on a plain session."""
    with SessionLocal() as s:
        s.execute(text("DELETE FROM cases WHERE tenant_id IN (:a, :b)"), {"a": TENANT_A, "b": TENANT_B})
        for tid, name in ((TENANT_A, "Firm A"), (TENANT_B, "Firm B")):
            if s.get(Tenant, tid) is None:
                s.add(Tenant(id=tid, name=name))
        s.commit()


def _make_case(tenant_id: uuid.UUID, caller: str) -> None:
    with tenant_session(str(tenant_id)) as s:
        s.add(
            Case(
                tenant_id=tenant_id,
                status=CaseStatus.NEW,
                case_type=CaseType.MVA,
                caller_name=caller,
            )
        )
        s.commit()


def test_tenant_sees_only_own_case(two_tenants: None) -> None:
    _make_case(TENANT_A, "Alice")
    _make_case(TENANT_B, "Bob")

    with tenant_session(str(TENANT_A)) as s:
        cases = s.scalars(select(Case)).all()

    assert len(cases) == 1
    assert cases[0].caller_name == "Alice"
    assert cases[0].tenant_id == TENANT_A


def test_cross_tenant_insert_is_rejected(two_tenants: None) -> None:
    """WITH CHECK: a session scoped to A cannot write a row owned by B."""
    from sqlalchemy.exc import ProgrammingError

    with pytest.raises(ProgrammingError):
        with tenant_session(str(TENANT_A)) as s:
            s.add(Case(tenant_id=TENANT_B, status=CaseStatus.NEW, case_type=CaseType.MVA))
            s.commit()


def test_unscoped_session_sees_nothing(two_tenants: None) -> None:
    """Missing GUC must fail closed, not open."""
    _make_case(TENANT_A, "Alice")
    with SessionLocal() as s:
        s.execute(text(f"SET LOCAL ROLE {APP_ROLE}"))  # no app.tenant_id set
        assert s.scalars(select(Case)).all() == []
