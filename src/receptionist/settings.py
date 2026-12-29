"""Settings from the environment (a .env file is read if present). Keys are never logged."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from receptionist.clinic_profile import DEFAULT_CLINIC
from receptionist.fault_switch import FaultSwitch


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    clinic_file: Path
    stt_model: str
    tts_model: str
    llm_model: str
    fallback_llm_model: str | None
    transfer_to: str | None       # E.164 number for cold transfer; unset means "take a message instead"
    webhook_url: str | None
    webhook_token: str | None
    faults: FaultSwitch

    @property
    def calendar_db(self) -> Path:
        return self.data_dir / "calendar.sqlite"

    @property
    def calls_db(self) -> Path:
        return self.data_dir / "calls.sqlite"

    @property
    def turn_log(self) -> Path:
        return self.data_dir / "turns.jsonl"


def _optional(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("RECEPTIONIST_DATA_DIR", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        clinic_file=Path(os.environ.get("RECEPTIONIST_CLINIC_FILE", str(DEFAULT_CLINIC))),
        stt_model=os.environ.get("RECEPTIONIST_STT_MODEL", "nova-3"),
        tts_model=os.environ.get("RECEPTIONIST_TTS_MODEL", "aura-2-asteria-en"),
        llm_model=os.environ.get("RECEPTIONIST_LLM_MODEL", "gemini-3.5-flash-lite"),
        fallback_llm_model=_optional("RECEPTIONIST_FALLBACK_LLM_MODEL"),
        transfer_to=_optional("RECEPTIONIST_TRANSFER_TO"),
        webhook_url=_optional("RECEPTIONIST_WEBHOOK_URL"),
        webhook_token=_optional("RECEPTIONIST_WEBHOOK_TOKEN"),
        faults=FaultSwitch.from_text(os.environ.get("RECEPTIONIST_FAULTS")),
    )
