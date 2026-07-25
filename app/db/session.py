from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

# Unprivileged role that application queries run as. The connection role is
# the DB owner/superuser, and superusers bypass RLS unconditionally -- so
# every tenant-scoped transaction switches into this role first.
# Created by migration 0001. Fixed identifier, never user input.
APP_ROLE = "wayco_app"

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)

# set_config(..., is_local => true) is SET LOCAL, but takes a bind param.
_SET_LOCAL_TENANT = text("SELECT set_config('app.tenant_id', :tid, true)")
_SET_LOCAL_ROLE = text(f"SET LOCAL ROLE {APP_ROLE}")


@contextmanager
def tenant_session(tenant_id: str | None = None) -> Iterator[Session]:
    """Session whose every transaction is scoped to one tenant by RLS.

    Both the role and the GUC are SET LOCAL, so they die with the
    transaction -- the after_begin hook re-applies them, otherwise the first
    query after a commit would run unscoped and quietly see everything.
    """
    tid = str(tenant_id or settings.DEFAULT_TENANT_ID)
    session = SessionLocal()

    @event.listens_for(session, "after_begin")
    def _scope(sess: Session, transaction, connection) -> None:  # noqa: ANN001
        connection.execute(_SET_LOCAL_ROLE)
        connection.execute(_SET_LOCAL_TENANT, {"tid": tid})

    try:
        session.execute(text("SELECT 1"))  # forces after_begin to fire now
        yield session
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency."""
    with tenant_session() as session:
        yield session
