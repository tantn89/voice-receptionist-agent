# voice-receptionist-agent

**A phone agent that books, moves and cancels appointments for a dental clinic. Can you tell,
from its logs alone, why a particular call went wrong?**

> **Sample project, not a client engagement.** The clinic (Bright Smile Dental), its callers and
> every phone number in this repo are made up. Every number below comes from a saved run under
> [`results/`](results/) (runs on 2026-12-29). The agent has taken two test calls from its developer
> (one by phone, one by microphone), never from real patients.

An AI receptionist in Python on [LiveKit Agents](https://docs.livekit.io/agents/). It answers a
phone number, answers questions from the clinic's own facts, checks free times, books, moves and
cancels appointments, takes messages, and hands the caller to a person when it should. When a call
ends it writes a structured record to SQLite and posts it to a CRM webhook.

Most voice-agent demos stop at "it talks". This one is built for the part that comes after: every
call leaves a timeline (what the caller said, which tool ran with which arguments, how long each
stage took, what failed), and the failure modes are planted and tested.

| What was checked | Result | Evidence |
|---|---|---|
| Scripted calls, real model (Gemini 3.5 Flash-Lite), the scenarios' fixed caller lines, on the reviewed code | **11/11** completed calls passed; the 12th never got an answer from the model API (free-tier limits), so it counts as not run, not passed | [`scenarios-live-fixed-lines.json`](results/scenarios-live-fixed-lines.json) |
| The same calls with a second model playing the caller from a goal (Groq gpt-oss-120b) | run 1 **9/12**, run 2 **21/24**, both on earlier code; each failure was read and fixed (see [what the live runs caught](#what-the-live-runs-caught)). A run on the final code is still to do: both free tiers' daily quotas ran out | [`run1`](results/scenarios-live-model-caller-run1.json), [`run2`](results/scenarios-live-model-caller-run2.json) |
| 100 calls at once racing for one slot, one worker process (text mode) | exactly **1** booking, 0 crashed calls | [`load-test-text-mode.json`](results/load-test-text-mode.json) |
| 100 calls at once booking different slots | **100/100** booked, 0 double bookings; booking tool p50 433 ms, p95 1.5 s | same |
| A calendar write held up past its 8-second budget | rolled back, never committed after the caller was told it failed (tested) | [`test_voice_agent_text_mode.py`](tests/test_voice_agent_text_mode.py) |
| Offline tests (no key, no network) | 57 tests, including the 12 scripted calls, in CI | [`ci.yml`](.github/workflows/ci.yml) |
| One real phone call: a Vietnamese mobile to the LiveKit US number, worker in Vietnam | booked a cleaning after reading the details back, answered an insurance question (speech-to-text heard "data dental", the lookup still found Delta Dental), said goodbye and hung up. Caller stops talking to agent audio: p50 **2.0 s**, worst **7.1 s** on the turn that also ran a tool. Speech-to-text 0.35 s, first audio 0.25 s, model first token p50 0.85 s | [`real-phone-call-20261229.txt`](results/real-phone-call-20261229.txt), [`latency-real-calls-20261229.json`](results/latency-real-calls-20261229.json) |

---

## The problem

A receptionist that answers the phone is easy to demo and hard to run:
- It says 3 pm is taken because the tool only listed the first six free times.
- It tells a caller "we don't offer Invisalign" when nobody told it that.
- It books before the caller has confirmed the time.
- The booking system is slow, the caller hears "sorry, nothing was booked", and the booking lands
  a second later anyway.
- Two callers get the same slot.
- The CRM is down and the call is lost.
- Something goes wrong and nobody can say which part: speech-to-text, the model, a tool or the
  phone line.

All of these happened or were provoked while building this; the fixes are in the code and tests.

## How it works

```mermaid
flowchart LR
    P["Phone call<br/>LiveKit number"] --> S["Speech to text<br/>Deepgram Nova-3"]
    S --> T["Turn detection<br/>LiveKit"]
    T --> M["Model<br/>Gemini 3.5 Flash-Lite,<br/>Groq fallback"]
    M <--> K["Tools<br/>8 s budget each"]
    K <--> C[("Calendar<br/>SQLite")]
    M --> V["Text to speech<br/>Deepgram Aura-2"] --> P
    K -.-> L[("Turn log<br/>JSONL")]
    M -.-> L
    P -->|call ends| R[("Call record<br/>SQLite")] --> W["CRM webhook<br/>3 attempts"]
```

- **The tools are plain Python** ([`receptionist_tools.py`](src/receptionist/receptionist_tools.py)).
  `check_availability`, `book_appointment`, `find_appointments`, `reschedule_appointment`,
  `cancel_appointment`, `lookup_clinic_info`, `take_message`, plus `transfer_to_human` and
  `end_call` in the voice layer. Each one checks its input (date form, past dates, the booking
  window, phone length, text length) and returns one sentence for the model to say. A refusal
  carries a reason the caller can hear ("the 18th is not available: staff training").
- **The calendar cannot double-book** ([`appointment_calendar.py`](src/receptionist/appointment_calendar.py)).
  Every write is a `BEGIN IMMEDIATE` transaction that re-checks the slot inside it. Times are stored
  in UTC so ordering survives daylight-saving changes. Free times come back as ranges
  ("8:30 AM to 11:00 AM, 1:00 PM to 6:00 PM"), never a cut list.
- **Tool budgets are enforced where the write happens** ([`tool_deadline.py`](src/receptionist/tool_deadline.py)).
  Tools run in a worker thread, and a timeout in the voice layer cannot stop a thread. So the
  deadline travels into the thread: SQLite waits for its lock only until the deadline, and the
  calendar checks it again just before `COMMIT`. A write either commits inside the budget and is
  reported, or is rolled back.
- **The LiveKit layer is thin** ([`voice_agent.py`](src/receptionist/voice_agent.py),
  [`phone_worker.py`](src/receptionist/phone_worker.py)). It wraps the tools as function tools,
  runs one tool at a time per call, logs every call and result, and turns timeouts and crashes into
  "apologise and offer a message".
- **Every call is a timeline** ([`turn_log.py`](src/receptionist/turn_log.py),
  [`session_events.py`](src/receptionist/session_events.py)). One JSON line per event: caller
  transcript, agent reply, tool call and result with duration, per-stage latency from LiveKit's
  message metrics, faults and errors. Phone numbers are masked to their last three digits
  everywhere, nested tool arguments included.
- **Transfer is real but off by default.** With `RECEPTIONIST_TRANSFER_TO` set and a SIP trunk that
  allows REFER, the agent cold-transfers the caller; the record says "transferred" only after the
  transfer succeeds. Without one (the free LiveKit number cannot transfer), the agent says nobody is
  free and takes a message.

## What the live runs caught

The scenario runner plays twelve front-desk calls against the real model and checks the calendar
and the call record afterwards, never the wording. A second model playing the caller from a goal
found things the fixed lines did not:

| Run | Found | Fix |
|---|---|---|
| model caller, run 1 (9/12) | The agent told a caller "we do not offer Invisalign": an answer that is not in the clinic's facts. | The instructions now send every unanswered question to `lookup_clinic_info` and forbid saying what the clinic does or does not offer unless a tool says so. |
| run 1 | It booked while the caller was already saying goodbye, without reading the details back. | "No yes, no change", even when the caller is in a hurry. |
| run 2 (21/24) | It told a caller 3 pm was not open on a day that was free. The tool listed six times and "and 7 more"; the model read the missing times as taken. | Free times are returned as ranges; `check_availability` also takes an exact time and answers yes or no. |
| run 2 | Two failures were the simulated caller saying goodbye before answering the agent's confirmation question. | Not an agent bug; the caller's instructions were tightened. |

## Run it

Offline, no key (about 20 seconds):

```bash
uv sync
uv run pytest                        # 57 tests, including the 12 scripted calls
uv run python scripts/demo.py        # scripted calls, one call's timeline, two planted faults
uv run python scripts/load_test.py   # 1 to 100 concurrent calls in text mode
```

Live model, still no phone (needs `GOOGLE_API_KEY`, and `GROQ_API_KEY` for the model caller):

```bash
uv run python scripts/run_scenarios.py --live --turn-pause 5
uv run python scripts/run_scenarios.py --live --model-caller --turn-pause 5 --repeat 2
```

Voice: copy `.env.example` to `.env` and fill in Deepgram, Google and (for a phone number) LiveKit
Cloud keys.

```bash
uv run python -m receptionist.phone_worker console   # talk through your microphone
uv run python -m receptionist.phone_worker dev       # register with LiveKit Cloud and take calls
```

To take real calls, rent a LiveKit phone number and point a dispatch rule at the agent name
`receptionist` (see LiveKit's telephony docs). Then read any call back:

```bash
uv run python scripts/call_report.py --list
uv run python scripts/call_report.py <call_id>
uv run python scripts/call_report.py --latency
```

[`docs/debugging-a-broken-call.md`](docs/debugging-a-broken-call.md) shows how to read a timeline
and what each planted fault (`RECEPTIONIST_FAULTS=tool_timeout,misheard_date,webhook_down`) looks
like.

## Limits

- **Two real calls are a sample, not a benchmark.** One phone call and one microphone call give 7
  agent turns with timings. The slow turns are the model's first token, and the worst one includes
  a tool round trip (the model asks, the tool answers, the model speaks). They were measured from
  Vietnam through LiveKit's Japan region to US-hosted providers, with Gemini 3.1 Flash-Lite on a free
  tier; a worker near the providers would be faster. The text-mode scenario durations include
  deliberate pauses for the free tier's rate limit and say nothing about voice latency.
- **The load test leaves out speech.** It runs many calls in one worker process with a stand-in
  model that takes 0.6 s per reply. It measures the agent, tools and calendar under concurrency, not
  speech-to-text, text-to-speech or the phone line. Booking latency grows with concurrency because
  SQLite has one writer; a busier clinic would want Postgres.
- **Callers are identified by the phone number they say.** Finding, moving and cancelling an
  appointment needs the number it was booked under, as many small practices do on the phone. A real
  deployment should also check the SIP caller ID or a second detail (date of birth, an SMS code).
- **The cancellation policy is spoken, not enforced.** The agent tells callers about the 24-hour
  rule; the tool does not refuse late cancellations.
- **English only**, one fictional clinic, US time. Not a medical device: the agent does not give
  dental advice and sends emergencies to the first emergency slot or the emergency room.
- Model behaviour changes between versions and providers; the scenario runner is how to re-check it.
- **Security checks before publishing (2026-12-29):** every commit was searched for the real keys used
  in development and scanned with detect-secrets (nothing found); phone numbers are masked in logs and
  in `results/`. `pip-audit` reports one advisory, in Pillow 13.0.0 (GHSA-rr9w-vmjp-9cg9, a crafted
  TIFF can crash `ImageMath` division). Pillow arrives through the OpenAI/Groq plugins' image extra;
  this project never opens an image, and no fixed release exists yet.

## Repository map

| Path | What it holds |
|---|---|
| `src/receptionist/` | clinic profile, calendar, tools, call record, turn log, LiveKit agent and worker, scenario runner |
| `scenarios/front-desk-calls.toml` | the twelve scripted calls: caller lines, goal, expected outcome, offline script |
| `clinic/bright-smile-dental.toml` | the fictional clinic: hours, closed days, services, the facts the agent may share |
| `scripts/` | demo, scenario runner, load test, call report |
| `results/` | saved live runs and the load test |
| `docs/` | how to debug a broken call |
| `tests/` | offline tests |

MIT licence.
