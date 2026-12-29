"""Run the scripted front-desk calls and save a scored report.

    uv run python scripts/run_scenarios.py                           # offline, stand-in model, no key
    uv run python scripts/run_scenarios.py --live                    # real model, the scenarios' fixed caller lines
    uv run python scripts/run_scenarios.py --live --model-caller     # real model on both sides of the call
    uv run python scripts/run_scenarios.py --live --repeat 3 --out results/scenarios-live.json

Live runs need GOOGLE_API_KEY (and GROQ_API_KEY when RECEPTIONIST_FALLBACK_LLM_MODEL is set).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from receptionist.scenario_runner import ScenarioResult, load_scenarios, run_scenario


def summarize(results: list[ScenarioResult]) -> dict[str, object]:
    passed = sum(r.passed for r in results)
    return {"runs": len(results), "passed": passed, "success_rate": round(passed / len(results), 3) if results else None,
            "tool_errors": sum(r.tool_errors for r in results),
            "mean_caller_turns": round(sum(r.turns for r in results) / len(results), 2) if results else None}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use the real model from the settings")
    parser.add_argument("--model-caller", action="store_true", help="a second model plays the caller (live only)")
    parser.add_argument("--only", help="run scenarios whose name contains this text")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", type=Path, help="write the scored report as JSON")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between scenarios (free-tier rate limits)")
    parser.add_argument("--turn-pause", type=float, default=0.0, help="seconds between caller turns (free-tier rate limits)")
    args = parser.parse_args()
    load_dotenv()

    scenarios = [s for s in load_scenarios() if not args.only or args.only in s.name]
    if not scenarios or args.repeat < 1:
        parser.error("no scenario selected (check --only) or --repeat below 1")
    model = caller_model = None
    if args.live:
        from receptionist.phone_worker import build_llm
        from receptionist.settings import load_settings

        settings = load_settings()
        model = build_llm(settings)
        if args.model_caller:
            # The caller runs on another provider when it can, so the two sides do not share one rate limit.
            if os.environ.get("GROQ_API_KEY"):
                from livekit.plugins import groq
                caller_model = groq.LLM(model=os.environ.get("RECEPTIONIST_CALLER_MODEL", "openai/gpt-oss-120b"),
                                        temperature=0.8)
            else:
                from livekit.plugins import google
                caller_model = google.LLM(model=settings.llm_model, temperature=0.8)

    results: list[ScenarioResult] = []
    errors: list[str] = []
    for round_number in range(args.repeat):
        for scenario in scenarios:
            caller = None
            if caller_model is not None:
                from receptionist.simulated_caller import model_caller
                caller = model_caller(caller_model, scenario)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data_dir:
                try:
                    result = await run_scenario(scenario, Path(data_dir), model=model, caller_turn=caller,
                                                turn_pause=args.turn_pause)
                except Exception as error:  # a provider outage is not a failed call; it is reported apart
                    errors.append(f"{scenario.name}: {type(error).__name__}: {str(error)[:200]}")
                    print(f"[{round_number + 1}] ERROR {scenario.name}: {type(error).__name__}")
                    continue
            results.append(result)
            if args.pause:
                await asyncio.sleep(args.pause)
            mark = "PASS" if result.passed else "FAIL"
            print(f"[{round_number + 1}] {mark} {scenario.name}: outcome={result.outcome} turns={result.turns} "
                  f"tool_errors={result.tool_errors} {result.seconds}s")
            for failure in result.failures:
                print(f"      - {failure}")
    summary = summarize(results) | {"infrastructure_errors": len(errors)}
    print(json.dumps(summary))
    if args.out:
        report = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                  "mode": "live" if args.live else "offline",
                  "caller": "model" if caller_model else "fixed lines",
                  "model": getattr(model, "model", "scripted") if model else "scripted",
                  "caller_model": getattr(caller_model, "model", None),
                  "summary": summary,
                  "infrastructure_errors": errors,
                  "results": [vars(r) for r in results]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0 if summary["passed"] == summary["runs"] and not errors else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
