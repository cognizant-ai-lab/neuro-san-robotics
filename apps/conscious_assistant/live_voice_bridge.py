"""Connect GPT-Live client delegations to the robot's native event agent."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from base64 import b64decode
from binascii import Error as Base64Error
from collections import deque
from collections.abc import Callable
from collections.abc import Coroutine
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from dataclasses import field
from datetime import UTC
from datetime import datetime
from typing import Any
from typing import Literal
from typing import TypeVar
from urllib.parse import quote
from uuid import uuid4

from aiohttp import ClientError
from aiohttp import ClientSession
from aiohttp import ClientTimeout
from aiohttp import ClientWebSocketResponse
from aiohttp import WSMsgType

from apps.conscious_assistant.live_speaker import LiveSpeaker
from coded_tools.unigo2.agent_events import dispatch_agent_event

LOGGER = logging.getLogger(__name__)
LIVE_SESSIONS_URL = "https://api.openai.com/v1/live/sessions"
LIVE_SIDEBAND_URL = "wss://api.openai.com/v1/live/sessions"
TRANSCRIPT_SETTLE_SECONDS = 0.35
TRANSCRIPT_MAX_AGE_MS = 5000
TRANSCRIPT_GAP_MS = 1500
HEARD_SETTLE_SECONDS = 0.75
HANDOFF_GRACE_SECONDS = 0.5
SPEECH_GAP_MS = 900
INTERRUPTED_AUDIO_TAIL_SECONDS = 1.0
OPEN_TIMEOUT_SECONDS = 20
REPLY_MAX_AGE_SECONDS = 65
INITIATIVE_IDLE_SECONDS = 2
THOUGHT_CHUNK_BYTES = 400
MAX_AUDIO_DELTA_B64_BYTES = 64_000  # One second of 24 kHz mono PCM16, base64-encoded.
VISUAL_REQUEST = re.compile(
    r"\b(?:"
    r"(?:what|who|how many people) (?:do|does|can|could) (?:you|your camera) see|"
    r"(?:what|who) are you (?:seeing|looking at)|"
    r"who (?:do|can|could) you (?:recogni[sz]e|identify)|"
    r"(?:do|can|could) you (?:recogni[sz]e|identify) "
    r"(?:me|us|anyone|someone|in front of you|(?:this|that) (?:face|person))|"
    r"(?:(?:can|could|do|can't|don't) you|you (?:can't|don't|cannot|do not)) "
    r"see (?:me|us|anything|anyone|someone|people|(?:a|any) person)|"
    r"(?:what(?: is|'s)|who(?: is|'s)|anyone|any people) "
    r"(?:in front of you|(?:in|on) (?:the|your) (?:view|frame|camera))|"
    r"(?:check|look at) (?:the|your) (?:camera|latest view)|"
    r"(?:do you have|you don't have) (?:a |any )?(?:live |camera )(?:image|view|feed)"
    r")\b|"
    r"\b(?:who is|who's) (?:there|that|this)(?: person)?[\s?.!]*$|"
    r"^is (?:[^\W\d_]+ ){1,3}(?:there|in view|in front of you)[\s?.!]*$|"
    r"^(?:do|can|could) you (?:see|recogni[sz]e) (?-i:[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2})"
    r"(?: right now)?[\s?.!]*$|"
    r"(?:چی|چه چیزی|چه کسی|کسی|چیزی|منو|من رو) (?:رو )?ن?می\s*بینی\b|"
    r"(?:کی|چه کسی|کسی|منو|من رو|من را|این آدم|این چهره) (?:رو |را )?ن?می\s*شناسید?\b|"
    r"(?:کی|چه کسی) (?:جلوت|جلوته|روبروت|روبهروته)\b|"
    r"^(?:آیا )?(?:[^\W\d_]+ ){1,3}(?:رو|را) ن?می\s*بینی[\s؟?.!]*$|"
    r"^(?:آیا )?(?:[^\W\d_]+ ){1,3}(?:اونجاست|آنجاست)[\s؟?.!]*$",
    re.IGNORECASE,
)
VISUAL_TEXT_NORMALIZATION = str.maketrans({"’": "'", "\u200c": "", "ي": "ی", "ك": "ک"})
CAMERA_QUESTION_TAIL = re.compile(
    r"[\s,?.!]*(?:is(?: that(?: (?:correct|right|true))?)?|correct|right|true)[\s,?.!]*", re.IGNORECASE,
)
SpeechRoute = Literal["live", "fallback", "discarded"]
Result = TypeVar("Result")


@dataclass
class _LiveSession:
    """State for one browser and its attached sideband, owned by the asyncio loop."""

    owner: str
    client: ClientSession
    session_id: str = ""
    socket: ClientWebSocketResponse | None = None
    reader: asyncio.Task[None] | None = None
    speaker: LiveSpeaker | None = None
    dispatch: asyncio.Task[None] | None = None
    handoff: asyncio.Task[None] | None = None
    handoff_offset_ms: int = -1
    settle: asyncio.Task[None] | None = None
    transcript: deque[tuple[int, int, str]] = field(default_factory=lambda: deque(maxlen=128))
    seen_events: deque[str] = field(default_factory=lambda: deque(maxlen=512))
    seen_delegations: deque[str] = field(default_factory=lambda: deque(maxlen=128))
    microphone_end_ms: int = -1
    microphone_sentence_ended: bool = False
    consumed_through_ms: int = -1
    heard_through_ms: int = -1
    shown_through_ms: int = -1
    reply_input_start_ms: int = -1
    reply_input_ms: int = -1
    request_id: str = ""
    latest_request_id: str = ""
    request_deadline: float = 0.0
    request_timeout: asyncio.TimerHandle | None = None
    delegation_id: str | None = None
    awaiting_delegation: bool = False
    camera_question_tail: str | None = None
    last_say: str = ""
    last_activity: float = 0.0
    speech_id: str = ""
    speech_text: str = ""
    speech_end_ms: int = -1
    speech_after_input_ms: int = -1
    audio_end_ms: int = -1
    voiced_start_ms: int = -1
    voiced_end_ms: int = -1
    playback_cutoff_ms: int = -1
    wait_for_quiet_until: float = 0.0
    closing: bool = False
    thought_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class LiveVoiceBridge:
    """Own one duplex session while Flask and Neuro SAN keep their existing lifecycles."""

    def __init__(
        self,
        api_key: str,
        model: str,
        robot_name: str,
        on_user_input: Callable[[str], None],
        on_closed: Callable[[str, str], None],
        *,
        on_heard: Callable[[str], None] | None = None,
        on_speech: Callable[[str, str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._robot_name = robot_name
        self._on_user_input = on_user_input
        self._on_closed = on_closed
        self._on_heard = on_heard
        self._on_speech = on_speech
        self._on_status = on_status
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._closed = False
        self._session: _LiveSession | None = None

    def is_active(self) -> bool:
        """Report whether Live currently owns the voice input and output."""
        return self._active.is_set()

    def is_current_turn(self, request_id: str) -> bool:
        """Check a native callback or not-yet-dispatched typed turn from Flask."""
        session = self._session
        return (
            session is not None and not session.closing and bool(request_id) and request_id == session.latest_request_id
        )

    def connect(self, owner: str, sdp: str) -> dict[str, str] | None:
        """Negotiate a session, or return None if a browser already owns voice."""
        future = self._submit(self._connect, owner, sdp)
        if future is None:
            raise RuntimeError("Live voice is shutting down")
        try:
            return future.result(timeout=OPEN_TIMEOUT_SECONDS)
        except FutureTimeout:
            future.cancel()
            raise

    def disconnect(self, owner: str, session_id: str | None = None) -> None:
        """End a session owned by the disconnecting browser."""
        self._submit(self._disconnect, owner, session_id, start=False)

    def interrupt(self, owner: str) -> None:
        """Discard a pending reply after the active browser requests the floor."""
        self._submit(self._interrupt, owner, start=False)

    def begin_text_turn(self) -> str:
        """Correlate a typed request with the active speaker if Live is connected."""
        future = self._submit(self._begin_text_turn, start=False)
        if future is None:
            return ""
        try:
            return future.result(timeout=2)
        except FutureTimeout:
            future.cancel()
            LOGGER.warning("Timed out preparing a Live text turn")
            return ""

    def publish(self, text: str, request_id: str = "", *, initiative: bool = False) -> SpeechRoute:
        """Route agent speech once, rejecting callbacks from superseded Live turns."""
        future = self._submit(self._publish, text, request_id, initiative, start=False)
        if future is None:
            return "discarded" if request_id else "fallback"
        try:
            return future.result(timeout=2)
        except FutureTimeout:
            future.cancel()
            LOGGER.warning("Timed out routing an agent announcement to Live voice")
            return "discarded" if request_id else "fallback"

    def share_thought(self, text: str, request_id: str = "") -> None:
        """Give an active Live session the same public update the Thoughts pane received."""
        if self.is_active():
            published_at = datetime.now(UTC)
            self._submit(self._share_thought, text, request_id, published_at, start=False)

    def stop(self) -> None:
        """Close the active session and join the sideband thread on app shutdown."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        future = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
        try:
            future.result(timeout=3)
        except FutureTimeout:
            future.cancel()
            LOGGER.warning("Timed out closing Live voice")
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)

    def _submit(
        self,
        operation: Callable[..., Coroutine[Any, Any, Result]],
        *args: Any,
        start: bool = True,
    ) -> Future[Result] | None:
        """Start the loop lazily and marshal an operation from a Flask thread."""
        with self._lock:
            if self._closed or (self._loop is None and not start):
                return None
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._run, args=(self._loop,), name="live-voice", daemon=True)
                self._thread.start()
            return asyncio.run_coroutine_threadsafe(operation(*args), self._loop)

    @staticmethod
    def _run(loop: asyncio.AbstractEventLoop) -> None:
        """Run the loop and release its resources on exit."""
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _session_config(self) -> dict[str, Any]:
        """Keep conversation in Live and substantive robot decisions in Neuro SAN."""
        return {
            "model": self._model,
            "instructions": (
                f"You are the voice of {self._robot_name}, a robot dog. "
                "Use a warm, feminine voice with a light Scottish accent. "
                "Only conscious_agent can check the robot's camera. "
                "Speak when addressed or when the backend provides an announcement.\n\n"
                "You will get updates from the Thoughts, which reflect your thoughts.\n\n"
                "Backchannel policy: Listen quietly while people speak.\n\n"
                "Interruption policy: Yield promptly when interrupted and listen to the new request.\n\n"
                "Delegation policy:\n"
                "Backend tools:\n"
                "- conscious_agent: Your connected robot brain. It handles robot capabilities and actions, "
                "navigation and location, the robot's camera detections, memory, and substantive questions.\n"
                "If checking with conscious_agent takes a moment, you have the option to say something "
                "and then give the answer when the result comes back."
            ),
            "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
        }

    async def _connect(self, owner: str, sdp: str) -> dict[str, str] | None:
        """Attach the sideband before the browser receives the SDP answer."""
        if self._session is not None:
            return None
        headers = {"Authorization": f"Bearer {self._api_key}"}
        session = _LiveSession(owner, ClientSession(timeout=ClientTimeout(total=12, connect=4)))
        self._session = session
        try:
            payload = {"session": self._session_config(), "transport": {"type": "webrtc", "sdp": sdp}}
            async with session.client.post(
                LIVE_SESSIONS_URL,
                json=payload,
                headers=headers,
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                data = await response.json()
            details = data.get("session") if isinstance(data, dict) else None
            transport = data.get("transport") if isinstance(data, dict) else None
            session_id = details.get("id") if isinstance(details, dict) else None
            answer = transport.get("sdp") if isinstance(transport, dict) else None
            if not isinstance(session_id, str) or not session_id or not isinstance(answer, str) or not answer:
                raise ValueError("Live returned no session ID or SDP answer")
            session.session_id = session_id
            url = f"{LIVE_SIDEBAND_URL}/{quote(session_id, safe='')}/attach"
            async with asyncio.timeout(6):
                session.socket = await session.client.ws_connect(url, headers=headers, heartbeat=20)
            if self._session is not session or session.closing:
                raise ValueError("Browser disconnected during Live session setup")
            session.speaker = LiveSpeaker(on_error=self._on_status)
            self._active.set()
            session.reader = asyncio.create_task(self._read_sideband(session))
            return {"session_id": session_id, "sdp": answer}
        except (ClientError, OSError, TimeoutError, ValueError, asyncio.CancelledError):
            await self._close_session(session, notify=False)
            raise

    async def _read_sideband(self, session: _LiveSession) -> None:
        """Keep receiving events while delegated Neuro SAN work runs independently."""
        socket = session.socket
        if socket is None:
            return
        try:
            async for message in socket:
                if message.type == WSMsgType.TEXT:
                    event = message.json()
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "session.closed":
                        return
                    await self._handle_event(session, event)
                elif message.type == WSMsgType.ERROR:
                    LOGGER.warning("Live sideband failed: %s", socket.exception())
        except (ClientError, OSError, TimeoutError, ValueError):
            LOGGER.exception("Could not read the Live sideband")
        finally:
            await self._close_session(session)

    async def _handle_event(self, session: _LiveSession, event: dict[str, Any]) -> None:
        """Collect timestamped input and start each client delegation at most once."""
        if session.closing:
            return
        event_id = event.get("event_id")
        if isinstance(event_id, str):
            if event_id in session.seen_events:
                return
            session.seen_events.append(event_id)
        event_type = event.get("type")
        if event_type == "session.input_transcript.delta":
            self._record_transcript(session, event)
        elif event_type == "session.output_audio.delta":
            self._route_audio(session, event)
        elif event_type == "session.output_transcript.delta":
            self._record_speech(session, event)
        elif event_type == "session.delegation.created":
            delegation = event.get("delegation")
            if not isinstance(delegation, dict) or delegation.get("target") != "client":
                return
            delegation_id = delegation.get("id")
            offset_ms = event.get("offset_ms")
            if not isinstance(delegation_id, str) or not isinstance(offset_ms, int):
                return
            if not delegation_id or delegation_id in session.seen_delegations:
                return
            session.seen_delegations.append(delegation_id)
            self._schedule_handoff(session, delegation_id, offset_ms)
        elif event_type == "error":
            error = event.get("error")
            if isinstance(error, dict):
                LOGGER.warning("Live reported an error: %s", error.get("code", "unknown"))

    def _schedule_handoff(self, session: _LiveSession, delegation_id: str, offset_ms: int) -> None:
        """Settle a provider handoff without retiring the current turn until it is matched to speech."""
        if session.consumed_through_ms >= 0 and not self._utterance(session, offset_ms)[0]:
            gap = offset_ms - session.consumed_through_ms
            if (
                session.awaiting_delegation and session.request_id
                and session.reply_input_start_ms <= offset_ms and gap <= TRANSCRIPT_MAX_AGE_MS
                and not self._utterance(session)[0]
            ):
                # A fallback already sent this request. Bind its reply to the late provider handoff.
                session.delegation_id = delegation_id
                session.awaiting_delegation = False
                return
            if gap <= TRANSCRIPT_GAP_MS:
                return
        if offset_ms <= session.consumed_through_ms:
            return
        if session.handoff is not None and not session.handoff.done():
            if offset_ms <= session.handoff_offset_ms:
                return
            session.handoff.cancel()
        session.handoff_offset_ms = offset_ms
        session.handoff = asyncio.create_task(self._delegate(session, delegation_id, offset_ms))

    @staticmethod
    def _route_audio(session: _LiveSession, event: dict[str, Any]) -> None:
        """Hand reflected model audio to the robot speaker without blocking event reception."""
        if session.speaker is None:
            return
        delta, start, end = event.get("delta"), event.get("start_ms"), event.get("end_ms")
        if (
            not isinstance(delta, str)
            or not 0 < len(delta) <= MAX_AUDIO_DELTA_B64_BYTES
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end
        ):
            LOGGER.warning("Ignoring invalid reflected Live audio metadata")
            return
        try:
            pcm = b64decode(delta, validate=True)
        except (Base64Error, ValueError):
            LOGGER.warning("Ignoring invalid base64 in reflected Live audio")
            return
        if not pcm or len(pcm) % 2:
            LOGGER.warning("Ignoring reflected Live audio without aligned PCM16 samples")
            return
        session.audio_end_ms = max(session.audio_end_ms, end)
        if start < session.playback_cutoff_ms:
            return
        voiced = any(pcm)
        if session.wait_for_quiet_until:
            if voiced and time.monotonic() < session.wait_for_quiet_until:
                session.playback_cutoff_ms = end
                return
            session.wait_for_quiet_until = 0.0
            if not voiced:
                session.playback_cutoff_ms = end
                return
        if voiced:
            if session.voiced_end_ms < 0 or start - session.voiced_end_ms >= SPEECH_GAP_MS:
                session.voiced_start_ms = start
            session.voiced_end_ms = max(session.voiced_end_ms, end)
        session.speaker.enqueue(pcm, start, end)

    def _record_transcript(self, session: _LiveSession, event: dict[str, Any]) -> None:
        """Retain fresh microphone input and retire the turn it interrupts."""
        delta = event.get("delta")
        start = event.get("start_ms")
        end = event.get("end_ms")
        if (
            not isinstance(delta, str) or not isinstance(start, int) or not isinstance(end, int)
            or end <= max(start, session.consumed_through_ms)
        ):
            return
        session.transcript.append((start, end, delta))
        text = delta.strip()
        if text:
            session.last_activity = time.monotonic()
        has_words = any(char.isalnum() for char in text)
        ends_sentence = text.endswith((".", "?", "!", "؟"))
        during_playback = 0 <= session.voiced_start_ms <= start <= session.voiced_end_ms + SPEECH_GAP_MS
        if (has_words or ends_sentence) and not self._matches_recent_speech(session, text, during_playback):
            starts_new_utterance = self._record_microphone_timing(session, start, end, ends_sentence)
            tail = session.camera_question_tail
            if (
                has_words and session.request_id and tail is not None
                and abs(start - session.consumed_through_ms) <= TRANSCRIPT_GAP_MS
                and CAMERA_QUESTION_TAIL.fullmatch(tail + delta)
            ):
                # A late confirmation suffix belongs to the camera question already in flight.
                session.camera_question_tail = tail + delta
                session.consumed_through_ms = max(end, session.consumed_through_ms)
                session.reply_input_ms = max(end, session.reply_input_ms)
            elif has_words and starts_new_utterance:
                newer_turn = bool(session.latest_request_id) and start >= session.reply_input_ms
                if newer_turn or during_playback:
                    self._supersede(session)
                    self._cut_playback(session, start)
        if session.settle is not None:
            session.settle.cancel()
        session.settle = asyncio.create_task(self._settle_input(session))

    @staticmethod
    def _record_microphone_timing(session: _LiveSession, start: int, end: int, ends_sentence: bool) -> bool:
        """Keep adjacent microphone fragments together, even if the speaker has already started."""
        previous_end = session.microphone_end_ms
        gap = start - previous_end
        # Use the same gap as the transcript assembler: a delayed word can appear
        # after playback starts even though it belongs to the question being answered.
        starts_new_utterance = (
            previous_end < 0 or gap > TRANSCRIPT_GAP_MS or (gap > 0 and session.microphone_sentence_ended)
        )
        if end > previous_end:
            session.microphone_end_ms = end
            session.microphone_sentence_ended = ends_sentence
        return starts_new_utterance

    @staticmethod
    def _matches_recent_speech(session: _LiveSession, text: str, during_playback: bool) -> bool:
        """Avoid cutting playback on a microphone fragment that repeats recent robot speech."""
        if not during_playback:
            return False
        heard = re.findall(r"\w+", text.casefold())
        spoken = re.findall(r"\w+", session.speech_text.casefold())
        return bool(heard and f" {' '.join(heard)} " in f" {' '.join(spoken)} ")

    async def _settle_input(self, session: _LiveSession) -> None:
        """Show settled input and recover explicit requests when Live skips the handoff."""
        await asyncio.sleep(HEARD_SETTLE_SECONDS)
        text, start_ms, end_ms = self._utterance(session)
        if not text:
            return
        visual = self._is_visual_request(text)
        if not visual and not self._is_explicit_handoff(text):
            self._show_heard(session, text, end_ms)
            return
        await asyncio.sleep(HANDOFF_GRACE_SECONDS)
        if session.closing or end_ms <= session.consumed_through_ms:
            return
        # No model-generated delegation ID exists for this request. Use a
        # session-wide reply, and mark its transcript claimed before dispatch.
        self._supersede(session)
        session.dispatch = asyncio.create_task(
            self._dispatch_request(session, text, start_ms, end_ms, None, hold_for_camera=visual)
        )

    @staticmethod
    def _is_visual_request(text: str) -> bool:
        """Recognize common camera questions even when transcription punctuation varies."""
        return VISUAL_REQUEST.search(text.translate(VISUAL_TEXT_NORMALIZATION)) is not None

    @staticmethod
    def _is_explicit_handoff(text: str) -> bool:
        """Recover clear requests for the brain or its read-only capability/status answers."""
        pattern = (
            r"\b(?:conscious[\s_-]+agent|(?:ask|consult|check with|use|defer to) (?:your|the robot(?:'s)?) brain|"
            r"what (?:tools|capabilities) (?:do you have|can you use)|where are you(?: right now)?|"
            r"what can you do|(?:do you have|can you use) (?:any )?tool calls)\b|(?:مغزت|کانشس ایجنت)"
        )
        return re.search(pattern, text, flags=re.IGNORECASE) is not None

    def _show_heard(self, session: _LiveSession, text: str, end_ms: int) -> None:
        """Emit one Heard entry for a settled input passage."""
        if end_ms > session.heard_through_ms:
            session.heard_through_ms = end_ms
            if self._on_heard is not None:
                self._on_heard(text)

    def _show_user_turn(self, session: _LiveSession, text: str, end_ms: int) -> None:
        """Add addressed input to chat once, even when Live speaks before delegating."""
        if end_ms > session.shown_through_ms:
            session.shown_through_ms = end_ms
            self._on_user_input(text)

    def _record_speech(self, session: _LiveSession, event: dict[str, Any]) -> None:
        """Group assistant transcript deltas into chat bubbles on the media timeline."""
        delta, start, end = event.get("delta"), event.get("start_ms"), event.get("end_ms")
        if (
            not isinstance(delta, str) or not isinstance(start, int) or not isinstance(end, int)
            or end <= start or start < session.playback_cutoff_ms
            or time.monotonic() < session.wait_for_quiet_until
        ):
            return
        session.last_activity = time.monotonic()
        text, _, input_end = self._utterance(session, start)
        latest_input = max(input_end, session.consumed_through_ms)
        after_new_input = latest_input > session.speech_after_input_ms
        if not session.speech_id or start - session.speech_end_ms >= SPEECH_GAP_MS or after_new_input:
            session.speech_id = uuid4().hex
            session.speech_text = ""
            if text:
                self._show_heard(session, text, input_end)
                self._show_user_turn(session, text, input_end)
            session.speech_after_input_ms = latest_input
        session.speech_text = (session.speech_text + delta)[-4000:]
        session.speech_end_ms = max(session.speech_end_ms, end)
        if self._on_speech is not None and session.speech_text.strip():
            self._on_speech(session.speech_id, session.speech_text)

    async def _delegate(self, session: _LiveSession, delegation_id: str, offset_ms: int) -> None:
        """Dispatch a settled utterance. The native HTTP reply only acknowledges it."""
        # Live delegation carries a timestamp rather than text. Briefly allow deltas
        # for audio already spoken at that timestamp to arrive out of order.
        await asyncio.sleep(TRANSCRIPT_SETTLE_SECONDS)
        text, start_ms, end_ms = self._utterance(session, offset_ms)
        _, newest_start, newest_end = self._utterance(session)
        if not text:
            if session.consumed_through_ms < 0 and newest_end < 0:
                await self._send_context(session, "commentary", "I missed that. Could you repeat it?", delegation_id)
            return
        if newest_start > end_ms or newest_end > offset_ms + TRANSCRIPT_GAP_MS:
            return
        self._supersede(session)
        session.dispatch = asyncio.create_task(
            self._dispatch_request(
                session, text, start_ms, end_ms, delegation_id, hold_for_camera=self._is_visual_request(text),
            )
        )

    async def _dispatch_request(
        self,
        session: _LiveSession,
        text: str,
        start_ms: int,
        end_ms: int,
        delegation_id: str | None,
        *,
        hold_for_camera: bool = False,
    ) -> None:
        """Send one trusted event with a reply ID, leaving the sideband receiver free."""
        session.consumed_through_ms = end_ms
        request_id = uuid4().hex
        session.request_id = request_id
        session.latest_request_id = request_id
        session.request_deadline = time.monotonic() + REPLY_MAX_AGE_SECONDS
        session.reply_input_start_ms = start_ms
        session.reply_input_ms = end_ms
        session.delegation_id = delegation_id
        session.awaiting_delegation = delegation_id is None
        session.camera_question_tail = "" if hold_for_camera else None
        session.request_timeout = asyncio.get_running_loop().call_later(
            REPLY_MAX_AGE_SECONDS,
            self._report_reply_timeout,
            session,
            request_id,
        )
        self._show_heard(session, text, end_ms)
        self._show_user_turn(session, text, end_ms)
        LOGGER.info(
            "Dispatching Live voice request to conscious_agent (%s)",
            "delegation" if delegation_id else "explicit handoff",
        )
        if self._on_status is not None:
            self._on_status("Checking with conscious_agent…")
        if hold_for_camera:
            await self._send_context(
                session,
                "instructions",
                "For the camera question just asked, give the answer when the verified result arrives.",
                delegation_id,
            )
        if session.request_id != request_id:
            return
        if not await asyncio.to_thread(
            dispatch_agent_event,
            text,
            source="user",
            request_id=request_id,
            previous_speech=session.last_say,
            camera_question=hold_for_camera,
        ):
            if self._on_status is not None:
                self._on_status("conscious_agent could not be reached.")
            await self._publish("I couldn't reach my robot brain just now.", request_id)

    def _report_reply_timeout(self, session: _LiveSession, request_id: str) -> None:
        """Surface a missing native callback without interrupting a newer turn."""
        if session.request_id == request_id and not session.closing:
            session.request_id = ""
            session.latest_request_id = ""
            LOGGER.warning("conscious_agent did not publish a reply before the Live request expired")
            if self._on_status is not None:
                self._on_status("conscious_agent accepted the request but returned no reply.")

    @staticmethod
    def _utterance(session: _LiveSession, offset_ms: int | None = None) -> tuple[str, int, int]:
        """Select the newest contiguous, unclaimed words near the delegation timestamp."""
        fragments: list[tuple[int, int, str]] = []
        if offset_ms is None:
            offset_ms = max((end for _, end, _ in session.transcript), default=-1)
        for start, end, delta in sorted(session.transcript, key=lambda fragment: fragment[0], reverse=True):
            if start > offset_ms or end <= session.consumed_through_ms:
                continue
            if not fragments and end < offset_ms - TRANSCRIPT_MAX_AGE_MS:
                break
            if fragments and fragments[-1][0] - end > TRANSCRIPT_GAP_MS:
                break
            fragments.append((start, end, delta))
        text = "".join(delta for _, _, delta in reversed(fragments)).strip()[:2000]
        if not any(char.isalnum() for char in text):
            return "", -1, -1
        return text, fragments[-1][0], max(end for _, end, _ in fragments)

    async def _begin_text_turn(self) -> str:
        """Reserve an ID for a typed request whose answer should use Live."""
        session = self._session
        if session is None or session.socket is None or session.closing:
            return ""
        self._supersede(session)
        self._discard_unclaimed_input(session)
        self._cut_playback(session)
        request_id = uuid4().hex
        session.request_id = request_id
        session.latest_request_id = request_id
        session.request_deadline = time.monotonic() + REPLY_MAX_AGE_SECONDS
        session.last_activity = time.monotonic()
        session.delegation_id = None
        session.reply_input_ms = session.consumed_through_ms
        await self._send_context(session, "instructions", "Yield the floor while a typed request is handled.", None)
        return request_id

    async def _interrupt(self, owner: str) -> None:
        """Drop stale replies and ask Live to stop speaking when explicitly interrupted."""
        session = self._session
        if session is not None and session.owner == owner:
            self._supersede(session)
            self._discard_unclaimed_input(session)
            self._cut_playback(session)
            await self._send_context(session, "instructions", "Stop speaking now and listen.", None)

    @staticmethod
    def _discard_unclaimed_input(session: _LiveSession) -> None:
        """Consume speech captured before an explicit interruption on the shared media clock."""
        heard_end = max((end for _, end, _ in session.transcript), default=-1)
        session.consumed_through_ms = max(session.consumed_through_ms, heard_end, session.audio_end_ms)
        session.microphone_end_ms = -1
        session.microphone_sentence_ended = False
        for task in (session.settle, session.handoff):
            if task is not None and not task.done():
                task.cancel()

    @staticmethod
    def _cut_playback(session: _LiveSession, at_ms: int = -1) -> None:
        """Flush the speaker and drop the old audio tail until a quiet frame opens the next turn."""
        if session.speaker is not None:
            session.speaker.interrupt()
        session.playback_cutoff_ms = max(
            session.playback_cutoff_ms, session.audio_end_ms, session.speech_end_ms, at_ms,
        )
        session.wait_for_quiet_until = time.monotonic() + INTERRUPTED_AUDIO_TAIL_SECONDS
        session.voiced_start_ms = -1
        session.voiced_end_ms = -1

    @staticmethod
    def _supersede(session: _LiveSession) -> None:
        """Invalidate presentation without assuming a robot operation was canceled."""
        session.request_id = ""
        session.latest_request_id = ""
        session.awaiting_delegation = False
        session.camera_question_tail = None
        if session.request_timeout is not None:
            session.request_timeout.cancel()
            session.request_timeout = None
        if session.dispatch is not None and not session.dispatch.done():
            session.dispatch.cancel()

    async def _publish(self, text: str, request_id: str, initiative: bool = False) -> SpeechRoute:
        """Send correlated replies and unsolicited commentary through the same speaker."""
        session = self._session
        now = time.monotonic()
        if session is not None and session.request_deadline < now:
            session.request_id = ""
        if request_id and (session is None or session.request_id != request_id):
            return "discarded"
        if session is None or session.socket is None or session.socket.closed or session.closing:
            return "discarded" if request_id else "fallback"
        if initiative and (session.request_id or now - session.last_activity < INITIATIVE_IDLE_SECONDS):
            return "discarded"
        delegation_id = session.delegation_id if request_id else None
        if request_id:
            session.request_id = ""
            if session.request_timeout is not None:
                session.request_timeout.cancel()
                session.request_timeout = None
        if not text:
            return "discarded"
        if await self._send_context(session, "commentary", text, delegation_id):
            if request_id and request_id != session.latest_request_id:
                return "discarded"
            session.last_say = text
            session.last_activity = now
            return "live"
        return "discarded" if request_id else "fallback"

    async def _share_thought(self, text: str, request_id: str, published_at: datetime) -> None:
        """Append a published thought silently without changing voice ownership or turn state."""
        session = self._session
        if session is None or session.closing or not self.is_active():
            return
        timestamp = published_at.isoformat(timespec="milliseconds")
        remaining = text.strip().encode("utf-8", errors="replace")
        async with session.thought_lock:
            while remaining and self._session is session and not session.closing:
                if request_id and request_id != session.latest_request_id:
                    return
                # Keep long multilingual updates intact and in order across separate appends.
                chunk = remaining[:THOUGHT_CHUNK_BYTES].decode("utf-8", errors="ignore")
                context = f"Thoughts update published at {timestamp}: {chunk}"
                delegation_id = session.delegation_id if request_id and request_id == session.request_id else None
                if not await self._send_context(session, "thinking", context, delegation_id):
                    return
                remaining = remaining[len(chunk.encode("utf-8")):]

    @staticmethod
    async def _send_context(
        session: _LiveSession,
        kind: str,
        text: str,
        delegation_id: str | None,
    ) -> bool:
        """Append session or delegation context over the attached control channel."""
        socket = session.socket
        if socket is None or socket.closed:
            return False
        try:
            async with asyncio.timeout(1):
                await socket.send_json(
                    {
                        "type": f"session.{kind}.append",
                        "event_id": uuid4().hex,
                        "delegation_id": delegation_id,
                        "content": text,
                    }
                )
        except (ClientError, OSError, TimeoutError):
            LOGGER.exception("Could not send Live %s update", kind)
            return False
        return True

    async def _disconnect(self, owner: str, session_id: str | None) -> None:
        """Release a session only if the request still matches its owner."""
        session = self._session
        if session is not None and session.owner == owner and session_id in (None, session.session_id):
            await self._close_session(session, graceful=True)

    async def _shutdown(self) -> None:
        """Stop the current sideband before the event loop exits."""
        if self._session is not None:
            await self._close_session(self._session, graceful=True)

    async def _close_session(
        self,
        session: _LiveSession,
        *,
        graceful: bool = False,
        notify: bool = True,
    ) -> None:
        """Release session resources once, even if both connections close together."""
        if self._session is not session or session.closing:
            return
        session.closing = True
        self._supersede(session)
        self._discard_unclaimed_input(session)
        if session.speaker is not None:
            await session.speaker.close()
        reader, socket = session.reader, session.socket
        if graceful and socket is not None and not socket.closed:
            try:
                async with asyncio.timeout(1):
                    await socket.send_json({"type": "session.close"})
                    if reader is not None:
                        await asyncio.shield(reader)
            except (ClientError, OSError, TimeoutError):
                LOGGER.debug("Live closed before acknowledging session shutdown", exc_info=True)
        await session.client.close()
        if reader is not None and reader is not asyncio.current_task() and not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        self._session = None
        self._active.clear()
        if notify and session.session_id:
            self._on_closed(session.owner, session.session_id)
