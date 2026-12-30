"""The LiveKit worker that answers the phone.

    uv run python -m receptionist.phone_worker console   # talk through the PC's mic, no phone minutes
    uv run python -m receptionist.phone_worker dev       # register with LiveKit Cloud and take calls

Needs LIVEKIT_URL/API_KEY/API_SECRET (dev only), DEEPGRAM_API_KEY, GOOGLE_API_KEY and, for the
fallback model, GROQ_API_KEY. See .env.example.
"""

from __future__ import annotations

import logging
import uuid

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, AgentSession, JobContext, JobExecutorType, JobProcess, cli, inference, llm
from livekit.plugins import deepgram, google, groq

from receptionist.call_setup import finish_call, open_call
from receptionist.receptionist_prompt import GREETING, build_instructions
from receptionist.session_events import attach_session_logging
from receptionist.settings import Settings, load_settings
from receptionist.voice_agent import Receptionist

log = logging.getLogger("receptionist")
AGENT_NAME = "receptionist"


def build_llm(settings: Settings) -> llm.LLM:
    primary = google.LLM(model=settings.llm_model, temperature=0.3, thinking_config={"thinking_level": "minimal"})
    if not settings.fallback_llm_model:
        return primary
    return llm.FallbackAdapter([primary, groq.LLM(model=settings.fallback_llm_model, temperature=0.3)])


def build_session(settings: Settings) -> AgentSession:
    return AgentSession(
        stt=deepgram.STT(model=settings.stt_model, language="en"),
        llm=build_llm(settings),
        tts=deepgram.TTS(model=settings.tts_model),
        turn_handling={"turn_detection": inference.TurnDetector()},
        max_tool_steps=4,
        user_away_timeout=20.0,
    )


def warm_up_audio(_process: JobProcess) -> None:
    """Build one resampler before any call starts. On Windows the native resampler's FFT tables are
    filled lazily and not safely from two threads at once: two calls (or a call's input and its
    output) starting together tripped an assertion in livekit_ffi.dll."""
    rtc.AudioResampler(48000, 16000).push(rtc.AudioFrame.create(48000, 1, 480))


# One process per call: a crash in native audio code then ends that call, not every call on the worker.
server = AgentServer(job_executor_type=JobExecutorType.PROCESS, setup_fnc=warm_up_audio)


@server.rtc_session(agent_name=AGENT_NAME)
async def answer_call(ctx: JobContext) -> None:
    settings = load_settings()
    caller: rtc.RemoteParticipant | None = None
    number = None
    if not ctx.is_fake_job():  # console mode has no room to join and no caller to wait for
        await ctx.connect()
        caller = await ctx.wait_for_participant()
        if caller.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            number = caller.attributes.get("sip.phoneNumber")
    call_id = f"call-{uuid.uuid4().hex[:12]}"

    async def transfer(reason: str) -> bool:
        if caller is None:
            return False
        try:
            await ctx.transfer_sip_participant(caller, f"tel:{settings.transfer_to}")
            return True
        except Exception as error:  # the reason is caller-controlled text, so it stays out of the worker log
            log.warning("transfer failed for %s: %s", call_id, type(error).__name__)
            return False

    can_transfer = bool(settings.transfer_to) and caller is not None and number is not None
    services = open_call(settings, call_id, number, transfer=transfer if can_transfer else None)
    clinic = services.tools.clinic
    session = build_session(settings)
    attach_session_logging(session, services.turn_log, services.tools.record)

    async def on_shutdown() -> None:
        await finish_call(settings, services)

    ctx.add_shutdown_callback(on_shutdown)
    agent = Receptionist(services, build_instructions(clinic, services.tools.clock()),
                         greeting=GREETING.format(name=clinic.name))
    # No LiveKit-side recording: the turn log is the record, and caller audio stays off the cloud.
    await session.start(room=ctx.room, agent=agent, record=False)


if __name__ == "__main__":
    load_dotenv()
    cli.run_app(server)
