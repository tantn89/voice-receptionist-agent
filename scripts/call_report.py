"""Print one call as a timeline, list the calls in a turn log, or sum up latency per stage.

    uv run python scripts/call_report.py --list
    uv run python scripts/call_report.py call-1a2b3c4d5e6f
    uv run python scripts/call_report.py --latency [--out results/latency-real-calls.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from receptionist.call_record import CallRecordStore
from receptionist.call_timeline import call_ids, latency_summary, timeline
from receptionist.turn_log import mask_phone


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("call_id", nargs="?")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    log_path = args.data_dir / "turns.jsonl"
    if not log_path.exists():
        print(f"no turn log at {log_path}", file=sys.stderr)
        return 1
    if args.list:
        for call_id in call_ids(log_path):
            print(call_id)
        return 0
    if args.latency:
        summary = latency_summary(log_path)
        print(json.dumps(summary, indent=2))
        if args.out:
            report = {"source": "turn log of real calls", "stages_ms": summary}
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0
    if not args.call_id:
        parser.error("give a call id, --list or --latency")
    for line in timeline(log_path, args.call_id):
        print(line)
    record = CallRecordStore(args.data_dir / "calls.sqlite").load(args.call_id)
    if record:
        # The stored record keeps the call-back number for the front desk; the report masks it.
        print(f"\nrecord: outcome={record['outcome']} intents={record['intents']} appointments={record['appointment_ids']} "
              f"tool_errors={record['tool_errors']}\nsummary: {mask_phone(str(record['summary']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
