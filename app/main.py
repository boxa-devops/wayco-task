from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app.agent.loop import preflight
from app.db.session import engine
from app.web.routes import router as web_router


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """One cheap Anthropic call before the app serves anything.

    A bad key or an empty balance otherwise shows up as a fallback line
    mid-call, which reads as a latency problem rather than a dead credential.
    Fail loudly at boot instead. SKIP_PREFLIGHT=1 for offline work.
    """
    if os.getenv("SKIP_PREFLIGHT") != "1":
        preflight()
    yield


app = FastAPI(title="Wayco PI Intake", lifespan=lifespan)
app.include_router(web_router)


@app.get("/health")
def health() -> dict[str, str]:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "ok", "db": "ok"}
