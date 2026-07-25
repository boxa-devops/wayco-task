# Wayco — AI voice intake for PI firms

## What it is

A voice intake agent that qualifies the caller against four hard stops and captures facts
through per-turn tool calls. Deterministic Python scores the lead and estimates a settlement
range capped at policy limits; SMS follow-ups chase missing documents. Rejecting a case,
sending a retainer, and generating a Letter of Representation each need a human approval row.

## Run it

```bash
# needs Python 3.12, Docker, an Anthropic API key
cp .env.example .env
uv sync                              # or: pip install -e . && pip install pytest
docker compose up -d                 # Postgres 16 on :5433
alembic upgrade head
python -m app.demo_seed              # 30 clinics, 5 cases
uvicorn app.main:app --reload
```

`.env` — every variable the app reads ([app/config.py](app/config.py)):

```ini
DATABASE_URL=postgresql+psycopg://wayco:wayco@localhost:5433/wayco
ANTHROPIC_API_KEY=                   # required; startup makes one real call
DEEPGRAM_API_KEY=                    # voice only
ELEVENLABS_API_KEY=                  # voice only
DEFAULT_TENANT_ID=00000000-0000-0000-0000-000000000001
SKIP_PREFLIGHT=                      # 1 to boot without an API key
ELEVENLABS_MODEL=eleven_flash_v2_5
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
DEEPGRAM_MODEL=nova-3-general
VOICE_IN_SAMPLE_RATE=16000
VOICE_OUT_SAMPLE_RATE=24000
RECORDINGS_DIR=recordings
SMS_BACKEND=fake                     # fake | twilio
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
TWILIO_FROM_NUMBER=
DOCUMENTS_DIR=documents
FIRM_NAME=Harbor & Vance LLP         # LOR letterhead; rest of the fields in config.py
FIRM_ATTORNEY=Dana R. Vance
```

```bash
pytest                                                        # 251 tests, no API key needed
python -m evals.runner --persona all --out evals/results.json
python -m evals.report --in evals/results.json --out evals/REPORT.md
python -m app.agent.loop                                      # same agent, no mic
# voice http://localhost:8000/voice · queue /cases · health /health
```

## Architecture

**Append-only fact store.** Every value is a `case_facts` row — `(case_id, key, value_json,
confidence, source, source_ref, observed_at)` — written only through
[store.py](app/facts/store.py). `key` is one of 40 `FactKey` members; `source` ranks
`HUMAN_VERIFIED > DOCUMENT_EXTRACTION > VOICE_TOOL_CALL > TRANSCRIPT_BACKFILL > INFERRED`.
[resolver.py](app/facts/resolver.py) picks a winner by rank, then confidence, then recency,
and returns the losers as conflicts. Columns on a case row would let the police report's
date of loss overwrite the caller's; here both survive and the case page shows which won.

**Per-turn tool calls, not a bulk transcript pass.** Nine Pydantic tools in
[tools.py](app/agent/tools.py) fire in the turn the fact appears, so each fact carries its
own confidence and source turn, validation errors return while the caller is on the line,
and `flag_disqualifier` ends the call mid-sentence. [backfill.py](app/agent/backfill.py) is
the one whole-transcript pass — after hang-up, at `TRANSCRIPT_BACKFILL`, confidence ≤0.7,
keys with no observation only.

**Deterministic scoring and settlement.** [app/domain/](app/domain/) is five pure modules
over dataclasses — no DB, no I/O, no model calls — each returning reason codes with its
result (`score=72, drivers=[...]`). [settlement.py](app/domain/settlement.py) applies the
policy-limit cap last and unconditionally, tagged `internal_only`. The LLM writes prose
and calls tools.

**Pipecat, and an outbox table.** Pipecat is a pipeline library, so the turn loop is
[loop.py](app/agent/loop.py); a hosted platform (Vapi, Retell) owns that loop and hands back
a transcript, which forecloses per-turn capture. Async work is one `outbox` table and
`run_due_followups` ([followup.py:394](app/comms/followup.py#L394)), re-deriving state from
the timeline before acting — Celery would add a broker and a second deployable to schedule
"send this text in four hours".

## Eval results

**The sweep has not been run in this environment.** `ANTHROPIC_API_KEY` is unset and every
persona turn is a real model call; `evals/results.json` and `evals/REPORT.md` do not exist.
Harness, 12 personas, and renderer are complete and covered by `tests/test_evals.py`; the
commands above write the table, pasted here verbatim.

Metrics are listed at [report.py:94-107](evals/report.py#L94-L107). **Hard-stop recall is a
gate, not a score** — 4 personas expect exactly one stop each (02 at-fault, 03 represented,
04 SOL expired, 05 no injury), so recall is scored over 4 detections and below 1.00 fails
the build. It is the union of two detectors reported separately — the agent's
`flag_disqualifier` call, and `domain.qualification` re-deriving stops from stored facts —
because a stop only the domain layer caught is a prompt bug. n = 12 personas covers the
paths, not the distribution of real callers. 251 unit tests pass over `app/domain/`,
`app/facts/`, `app/lor/`, `evals/pricing.py`.

## Measured

Real API calls, one machine, one network path; p95 from n=10 is one or two samples wide.
Unverified stages are instrumented but never logged to disk. Taken before the clause-boundary
release (6768a64) and turn-open filler (2ede021) landed, so the sentence hold and the silence
the caller hears are both lower now and un-re-measured.

| Per-turn stage (caller silent → first audible byte) | p50 | p95 |
|---|---:|---:|
| Deepgram final transcript, thread hand-off **[UNVERIFIED]** | — | — |
| LLM → first token (n=10) | 2,274 ms | 4,671 ms |
| `_Speaker` sentence hold (n=10) | 476 ms | 862 ms |
| ElevenLabs Flash v2.5 TTFB **[UNVERIFIED]** | ~150 ms | — |
| **Total** | **~2,900 ms** | **~5,700 ms** |

The 700 ms VAD window ([pipeline.py:80](app/voice/pipeline.py#L80)) is excluded — turn-taking
policy, not overhead. Turn-taking wants ~800 ms, so p50 is 3.6× over, and the cause is model
response latency: a 134-token request measured *slower* than the 7,443-token production one
(cache-parity suspect ordering; prompt size is not the dominant term either way).

| Cost, 5-minute call (20–25 turns) | | |
|---|---:|---|
| Intake agent, Opus 5 | $0.186 | measured; extrapolated from a 10-turn replay at $0.1056 |
| Transcript backfill, Haiku 4.5 | $0.003 | measured prompt size, one round trip |
| Deepgram nova-3 STT | $0.039 | list price |
| ElevenLabs Flash v2.5 | $0.11 | list price, varies several-fold by plan tier |
| **Total** | **~$0.34** | |

Prompt cache hit rate over the measured 10-turn call: **96.8%** (77,468 read / 812 written /
1,733 uncached). Without the breakpoint at [loop.py:515-525](app/agent/loop.py#L515-L525), 25
turns cost $1.76, not $0.32.

## Known gaps

- Barge-in stops playback but not the turn behind it: `run_turn` on a worker thread is uncancellable, so the interrupted reply is committed to the transcript as spoken ([pipeline.py:330](app/voice/pipeline.py#L330)).
- Outbox rows are selected without `FOR UPDATE SKIP LOCKED` and never move to `RUNNING`, so two workers double-send — single replica only ([followup.py:401-409](app/comms/followup.py#L401-L409)).
- A failed outbox task sets `FAILED` and never retries; `attempts` is incremented and never read. Documents are uploaded to the model twice (classify, then extract), with no page cap on PDFs.
- RLS is `FORCE`d on all five tenant tables under an unprivileged role, but there is no login: the tenant GUC comes from `DEFAULT_TENANT_ID`, and `decided_by` on approvals is the constant `"operator"`. No auth, no encryption at rest, no retention policy, no PII redaction in logs — and the system holds medical records.
- The SOL table holds 5 states (CA, NY, TX, FL, IL); anything else returns `UNKNOWN` and routes to a human. No tolling, no discovery rule, no government notice periods.
- E-signature is a status transition, not an envelope: the approval gate in front of it is real, the signing ceremony is mocked.
- Severity tiers 3 and 5 are unreachable: `FactKey` has no `fracture` or `permanent_impairment`, so a fracture scores as soft tissue.

## Deployment

Shadow mode: after-hours and overflow calls only — the ones that would otherwise hit voicemail.
Capture facts, score, log every qualification decision, act on none; every case goes to the
human queue in the morning, including the ones it wanted to disqualify. For two weeks the intake
team qualifies the same recorded calls blind, compared on hard-stop recall and false stops. Then
tune the prompt, extend the SOL table to the states that came up, recalibrate multipliers, and
expand by tier. A missed SOL is malpractice — no big-bang rollout.
