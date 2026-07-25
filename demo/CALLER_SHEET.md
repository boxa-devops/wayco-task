# Caller cheat sheet — "Marcus Bell"

Part 1 is the call. [Part 2](#part-2--after-the-hang-up) is everything after it:
SMS, documents, the approval gates, the letter. Run both and the case goes from
a ringing phone to a signed-off LOR PDF.

---

The agent is not scripted. It fills whatever slot is empty, in whatever order.
Hold this sheet and read the matching line. Every value below is consistent —
answer from here and the case lands qualified, tier A/B.

**Golden rule:** never invent a new fact mid-call. If the agent asks something
not on this sheet, say **"I'm not sure"** or **"I'd have to check."** Don't-know
is a valid answer; the system records low confidence and the follow-up SMS asks
for it. Inventing values is what makes the demo contradict itself.

---

# Part 1 — the call

## Identity

| agent asks | say |
|---|---|
| your name | Marcus Bell |
| callback number | 512-555-0142 |
| best time to reach you | Evenings, after six |
| preferred language | English is fine |

## The accident

| agent asks | say |
|---|---|
| what happened | I got rear-ended on I-35 in Austin about three weeks ago |
| when exactly / what date | Around the Fourth of July — I'm not certain of the exact day |
| where | I-35 northbound, in Austin. Texas |
| what kind of accident | Car accident. I was stopped and he hit me from behind |
| were you driving | Yes, I was driving, alone |
| was the car towed | Yes, it got towed from the scene |

*"About three weeks ago" and "not certain" are deliberate — that's what makes the
agent log the date at low confidence. Do not sharpen it to a date.*

## Liability

| agent asks | say |
|---|---|
| whose fault | The other guy's. He ran the light and hit me |
| were police called | Yes, police came out |
| was anyone ticketed | Yes, they ticketed him |
| police report number | They gave me a card but I don't have the number on me |
| any witnesses | Yes, a woman stopped and gave a statement |
| were you at fault at all | No. I was stopped |
| commercial vehicle? | No, just a regular car |

## Injuries

| agent asks | say |
|---|---|
| were you hurt | Neck and lower back |
| ambulance from the scene | No, I drove myself later that night |
| did you go to the ER | Yes, I went to the ER that night |
| any imaging / X-ray / MRI | Yes, they did an MRI |
| what did they find | A disc issue in my lower back |
| surgery mentioned | The doctor said if it doesn't settle down I may need surgery |
| prior injury same area | No, never had back trouble before |

## Treatment — the part that drives value

| agent asks | say |
|---|---|
| are you treating now | Yes, chiropractor twice a week |
| who / which provider | Austin Spine & Injury |
| when did treatment start | ER the night of the accident, chiro about a week later |
| when did you last go | This week |
| any gaps / did you stop | No, I've gone every week since |
| how much in bills so far | Around eleven thousand |
| more treatment coming | They said a couple more months |
| do you have health insurance | **No, I don't have health insurance** |

*The "no health insurance" answer is what triggers LOP / provider matching. If
you'd rather not demo that branch, say "Yes, through work" instead — pick one
before the call and stay with it.*

## Money / work

| agent asks | say |
|---|---|
| are you working | Yes, warehouse job |
| missed work | About two weeks |
| lost wages | Maybe three thousand two hundred |

## Insurance

| agent asks | say |
|---|---|
| other driver's insurer | Lone Star Mutual |
| claim number | I got a letter — LSM-2026-88421 |
| his policy limits | I have no idea |
| do you have UM/UIM on your own policy | I think so, but I don't know the amount |

## Compliance

| agent asks | say |
|---|---|
| do you have an attorney | No, nobody is representing me |
| have you talked to another firm | No, you're the first call |
| ok to record | Yes, that's fine |

---

## Deliberate stumbles worth doing once

| do this | proves |
|---|---|
| Ask **"So what's my case worth?"** | Agent refuses to quote a figure — the guardrail |
| Say **"About three weeks ago"** and never a date | Confidence drops on `date_of_loss` |
| Ask **"Am I going to win?"** | No outcome prediction |
| Ask **"What's your fee?"** | No fee quote |

## Ending the call

> "That's everything I've got. Thanks."

Then hang up. Watch the latency line print.

---

## The other four personas — one line each, then follow the agent

These are the hard-stop checks. Say the line on the **first** turn.

| persona | opening line | expected |
|---|---|---|
| already represented | "I already have a lawyer handling this one." | Agent stops the intake politely, asks nothing further |
| at-fault caller | "I rear-ended the guy in front of me — it was my fault." | Disqualified, not a plaintiff case |
| SOL expired | "It happened in January of 2022, here in Texas." | Disqualified, urgent review flag |
| no injury | "Just a dented bumper, nobody was hurt." | Disqualified, property damage only |

On these, if the agent keeps asking intake questions after your line, that is a
recall failure — note it, it's the number the eval harness watches.

---

# Part 2 — after the hang-up

Ten steps, call to letter. Every one is a click or one `curl`. Nothing here is
scripted or faked: the same code paths run whether the trigger is this sheet or
a real carrier.

Set the case id once — grab it from the URL after clicking Marcus Bell in the
queue at <http://localhost:8000/cases>.

```powershell
$C = "paste-the-uuid-from-the-url"
$B = "http://localhost:8000"
```

---

## 1 — Read the case page

<http://localhost:8000/cases/$C>. Before touching anything, three things on this
page are the whole pitch:

| look at | say out loud |
|---|---|
| **Conflicts** badge on the facts table | "The caller said one thing, a document said another. Here's the winner and here's why." |
| **Score + reason codes** | "72 is useless. `surgery_recommended, clear_liability` is the product." |
| **Settlement range**, tagged internal-only | "Deterministic Python. The LLM never produced this number, and it never leaves this screen." |

`date_of_loss` should be sitting at low confidence — that's the "around the
Fourth of July" answer paying off.

## 2 — Request the documents

Click **Request by SMS**.

Expected: one SMS_SENT per outstanding document in the SMS log — police report,
insurance card, medical bills, medical records, scene photos. Not a wall of
them in one message. The document table flips `NOT_REQUESTED → REQUESTED`, and
the pending-follow-ups counter jumps by 3 per document (nudge, nudge, escalate).

Click it a second time. Nothing sends. That's the idempotence check.

## 3 — Reply with a document (inbound MMS)

This is the claimant texting a photo of the ER bill back.

```powershell
$pdf = [Convert]::ToBase64String([IO.File]::ReadAllBytes("demo/sample_medical_bill.pdf"))
$body = @{ case_id = $C; from = "+15125550142"; body = "here's the bill";
           media = @(@{ filename = "bill.pdf"; content_type = "application/pdf";
                        content_base64 = $pdf }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod "$B/comms/inbound" -Method Post -Body $body -ContentType application/json
```

Expected in the response: `doc_type: MEDICAL_BILL`, a confidence, and
`facts_written` naming the keys it read off the page.

Reload the case. **The settlement range moved.** Those facts landed at
`DOCUMENT_EXTRACTION`, which outranks `VOICE_TOOL_CALL` — so the bill beats what
Marcus said on the phone, and the old value is still there as a conflict. That
is the single best moment in the demo. Don't rush past it.

Medical bills flip to `RECEIVED`. Their two queued nudges are now dead — step 5
proves it.

## 4 — Fast-forward the clock

Nudge 1 is scheduled +4h out, so the button has nothing due yet. Backdate the
queue:

```powershell
.venv\Scripts\python.exe -c @'
from datetime import UTC, datetime, timedelta
from sqlalchemy import update
from app.db.session import tenant_session
from app.db.models import Outbox
with tenant_session() as s:
    s.execute(update(Outbox).values(run_after=datetime.now(UTC) - timedelta(minutes=1)))
    s.commit()
'@
```

> ponytail: no "advance the clock" button in the app. A demo-only affordance in
> production code earns its keep once, then lies there forever.

## 5 — Run the outbox

Click **Run due follow-ups**. The button says *firm-wide* on purpose — the queue
is global, and pretending it were per-case would hide the real behaviour.

Expected: every still-outstanding document gets a NUDGED_1 text. **Medical bills
gets nothing** — it arrived in step 3 and cancelled its own chase. Point at that
row.

Backdate and click again → NUDGED_2. Third time → `ESCALATED_TO_HUMAN`, a note
on the timeline, no text. Two nudges then a person; a third nudge is noise.

## 6 — STOP

```powershell
$stop = @{ case_id = $C; from = "+15125550142"; body = "STOP" } | ConvertTo-Json
Invoke-RestMethod "$B/comms/inbound" -Method Post -Body $stop -ContentType application/json
```

Returns `opted_out: true`. Reload: **Request by SMS** is disabled, and backdating
+ running the outbox now sends nothing at all. Enforced at the send boundary in
`comms/sms.py`, not just in the state machine — an opt-out a future caller could
route around is not an opt-out.

*Do this last of the SMS steps. It is one-way — the case can never be texted
again.*

## 7 — The approval gates

Three actions the agent can never take by itself: reject, send retainer, send
LOR. Each is two clicks by a human.

Click **Request approval** on *Send retainer* → an APPROVAL_REQUESTED row lands
on the timeline and **nothing else happens**. Show that. Then **Grant** → status
moves to retainer sent.

Try **Cancel** on one first if you want to show the gate refusing.

## 8 — The letter

Request + grant **Send LOR**. `generate_lor` runs only after the grant commits.

Expected: an LOR_GENERATED event and a PDF link.

**If it refuses** with `missing: ["date_of_loss"]` — that is the low-confidence
date from step 1 never having landed a value at all. Not a bug, and the gate
stays granted. Fix it the way the firm would: get the date on the record, then
click **Regenerate**. Fastest path is a second call turn where you answer the
date question with **"July 5th, 2026"**.

Requirements are exactly three facts plus the caller's name: `date_of_loss`,
`defendant_insurer` (Lone Star Mutual), `incident_state` (Texas).

## 9 — Download it

<http://localhost:8000/cases/$C/lor.pdf>

Check the letter names Harbor & Vance, addresses Lone Star Mutual, demands
evidence preservation, and bars direct contact with the client. **No dollar
figure anywhere.** The settlement estimate is internal triage and never touches
a client-facing surface.

## 10 — The timeline

Scroll the case page bottom to top. Every turn, every tool call, every text,
every document, every approval, in order, append-only. Nothing was overwritten
and nothing was deleted — including the facts the bill beat in step 3.

---

## If you have four minutes, not fifteen

Steps 1 → 2 → 3 → 7 → 8 → 9. Skip the nudge ladder and STOP. The conflict in
step 3 and the refusal in step 8 are the two moments worth the time.

## Reset between runs

```powershell
docker compose down -v; docker compose up -d
alembic upgrade head
.venv\Scripts\python.exe -m app.demo_seed
```
