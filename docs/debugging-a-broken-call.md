# Debugging a broken call

Every call writes one JSON line per event to `data/turns.jsonl`, and one row to
`data/calls.sqlite` when it ends. A complaint like "the bot hung up on me" or "it booked the
wrong day" becomes a question you can answer from those two files.

```bash
uv run python scripts/call_report.py --list             # call ids, oldest first
uv run python scripts/call_report.py call-1a2b3c4d5e6f  # the call as a timeline, plus its record
uv run python scripts/call_report.py --latency          # p50 / p95 per stage over all calls
```

Phone numbers are masked to their last three digits before anything is written.

## Reading a timeline

| Line | Meaning |
|---|---|
| `caller: "..."` | the final transcript of a caller turn (after speech-to-text) |
| `agent : "..."` | what the agent said; `(cut off by the caller)` marks a barge-in |
| `tool   -> name(args)` | the model called a tool with these arguments |
| `tool   <- name ok in N ms: ...` | the tool's answer, which the model then puts in its own words |
| `tool   <- name FAILED: ...` | a refusal (the reason the caller hears), a timeout or a crash |
| `timing (user)` | `transcription_delay`: end of speech to final transcript; `end_of_turn_delay`: end of speech to "the caller has finished" |
| `timing (assistant)` | `llm_node_ttft`: model's first token; `tts_node_ttfb`: first audio; `e2e_latency`: caller stops talking to agent starts talking |
| `FAULT ...` | a planted fault fired (demo only) |
| `ERROR ...` | a provider or tool error, with whether the session could recover |

Where to look first:

- **"It booked the wrong day."** Find the `tool -> book_appointment` line and compare its `date`
  with the `caller:` line before it. If the transcript already holds the wrong day, it is
  speech-to-text. If the transcript is right and the arguments are wrong, it is the model's date
  conversion. If both are right, it is the calendar.
- **"It went quiet."** Look at the gap between a `caller:` line and the next `agent :` line and
  at the `timing (assistant)` line after it. A large `llm_node_ttft` is the model; a large
  `tts_node_ttfb` is speech synthesis; a long gap with no `timing` line and a `tool ->` line in
  between is a slow tool.
- **"It hung up on me."** The last lines show `call_end` with its reason, and whether
  `end_call` was called after a goodbye or an `ERROR` came first.
- **"The CRM never got the call."** The record row is written before the webhook, so check
  `calls.sqlite` first; the `crm_webhook` result line says whether delivery failed.

## Three planted faults

`RECEPTIONIST_FAULTS` switches them on (comma-separated). The offline demo
(`uv run python scripts/demo.py`) runs the first and the third; the timelines below come from it.
The second rewrites spoken turns only, so it shows up on real calls, not in the text-mode demo.

### 1. The calendar stalls (`tool_timeout`)

```
  0.01s  caller: "I'd like a cleaning tomorrow morning."
  0.01s  tool   -> check_availability({"service": "checkup", "date": "2027-01-05", "time": ""})
  0.01s  FAULT  tool_timeout {"tool": "check_availability", "stall_s": 30.0}
  8.06s  tool   <- check_availability FAILED: timed out after 8.0 s
  8.06s  agent : "Sorry, our booking system isn't answering and nothing was booked. Can I take a message ..."
  8.07s  tool   -> take_message({"caller_name": "Ana Silva", "phone": "***234", ...})
```

What happens: each tool call has an 8-second budget, and the calendar enforces it itself. The
tools run in a worker thread, and cancelling the waiting coroutine would not stop that thread.
So the deadline travels with the call into the thread: SQLite waits for its write lock only
until the deadline, and the calendar checks the deadline once more just before `COMMIT` and rolls
back if it has passed. A write either commits inside the budget and is reported to the caller,
or never commits. The model gets "the booking system did not answer in time, nothing was
changed, offer a message", and the record counts a tool error. The planted stall sleeps inside
that thread, on the same path a slow disk or a held lock would take. A test holds the write lock
from another connection past the budget and checks that no booking appears after it is released.

What to look for on a real line: a `tool ->` line followed by a `FAILED: timed out` line about
8 seconds later, and `tool_errors` above 0 on the record.

### 2. A date is misheard (`misheard_date`)

Speech-to-text turns "fifteenth" into "fifth". The fault rewrites the final transcript before
the model sees it and logs both versions:

```
FAULT  misheard_date {"heard": "the fifteenth please", "became": "the fifth please"}
```

What to look for on a real line: the `caller:` line already holds the wrong date, and the
`book_appointment` arguments follow it faithfully (the fault itself is unit-tested; how a real
model handles it has not been measured). The model is not at fault. The defence is
the read-back rule in the instructions ("repeat the details back and get a yes"): the caller
hears "the 5th" and corrects it before anything is booked.

### 3. The CRM is down (`webhook_down`)

```
  0.03s  FAULT  webhook_down {}
  1.54s  tool   <- crm_webhook FAILED: failed
```

What happens: the record is saved to SQLite first, then posted to the webhook with three
attempts of at most 2 seconds each and backoff, about 7.5 seconds at worst, which fits inside
LiveKit's shutdown budget. A failure is logged, never raised. The caller has already hung up, so the
call is not affected, and the row is there to resend from.
