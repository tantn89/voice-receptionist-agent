"""Every scripted call, offline: the real agent, tools, calendar and records, with a stand-in model."""

from __future__ import annotations

from pathlib import Path

import pytest

from receptionist.scenario_runner import load_scenarios, run_scenario

SCENARIOS = load_scenarios()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
async def test_scenario_offline(scenario, tmp_path: Path) -> None:
    result = await run_scenario(scenario, tmp_path)
    assert result.passed, result.failures


def test_there_are_enough_scenarios_to_mean_something() -> None:
    assert len(SCENARIOS) >= 12
