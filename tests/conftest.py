"""Test-wide defaults.

The app's startup preflight makes one real Anthropic call so a dead key or an
empty balance fails at boot rather than mid-call. Every `TestClient(app)` runs
that lifespan, so the suite turns it off -- the web tests are smoke tests, and
they should not need an API key or a network.

The suite also writes real files: uploads land under `DOCUMENTS_DIR` and LOR
PDFs are rendered to disk. Left at their defaults those land in the repo's
`documents/` and `recordings/`, and every run leaks two more directories that
nobody ever reads. Both are redirected into a scratch dir the OS reaps. Set
before `app.config` is imported, so `settings` picks them up.

Same story, worse consequence, for the database: six test modules write real
cases, facts and events, and pointed at the dev database they bury the demo
queue under hundreds of `Follow-up Test` rows. So the suite runs against its
own database on the same server, created and migrated on first use. Nothing to
provision by hand, and `pytest` can never again touch the data the demo needs.
"""

from __future__ import annotations

import os
import tempfile

import pytest

os.environ.setdefault("SKIP_PREFLIGHT", "1")

_scratch = tempfile.mkdtemp(prefix="wayco-tests-")
os.environ.setdefault("DOCUMENTS_DIR", os.path.join(_scratch, "documents"))
os.environ.setdefault("RECORDINGS_DIR", os.path.join(_scratch, "recordings"))

TEST_DB = "wayco_test"
DEFAULT_URL = "postgresql+psycopg://wayco:wayco@localhost:5433/wayco"


def _test_database_url() -> str:
    """The dev URL with the database name swapped, so a custom host, port or
    password in `.env` carries over and only the database differs.

    Resolved by hand rather than by importing `app.config`: that module builds
    its `settings` singleton at import time, so touching it here would freeze
    the *dev* URL in place before this line could change it.
    """
    url = os.environ.get("DATABASE_URL", "")
    if not url and os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            key, sep, value = line.partition("=")
            if sep and key.strip() == "DATABASE_URL":
                url = value.strip().strip("\"'")
                break
    base, _, _ = (url or DEFAULT_URL).rpartition("/")
    return f"{base}/{TEST_DB}"


os.environ["DATABASE_URL"] = _test_database_url()


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    """Create the test database if it is not there, then migrate it.

    ponytail: migrate-if-missing rather than drop-and-recreate every run. A
    re-run costs one no-op `alembic upgrade`, and the tables each test needs
    are the ones it creates itself -- no fixture in this suite depends on
    starting empty.
    """
    import psycopg
    from alembic import command
    from alembic.config import Config

    url = os.environ["DATABASE_URL"]
    admin = psycopg.connect(
        url.replace("postgresql+psycopg://", "postgresql://").replace(
            f"/{TEST_DB}", "/postgres"
        ),
        autocommit=True,
    )
    with admin:
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)
        ).fetchone()
        if not exists:
            # Identifier is the module constant above, never user input.
            admin.execute(f'CREATE DATABASE "{TEST_DB}"')

    cfg = Config(os.path.join(os.path.dirname(__file__), "..", "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")
