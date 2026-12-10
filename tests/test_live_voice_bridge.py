"""Exercise the robot's Live sideband with a mocked OpenAI transport."""

from __future__ import annotations

import asyncio
from base64 import b64encode
from collections.abc import AsyncIterator
from datetime import UTC
from datetime import datetime
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import patch

from aiohttp import ClientError
from aiohttp import ClientResponse
from aiohttp import ClientSession
from aiohttp import ClientWebSocketResponse
from aiohttp import WSMsgType

from apps.conscious_assistant.live_voice_bridge import LIVE_SESSIONS_URL
from apps.conscious_assistant.live_voice_bridge import LIVE_SIDEBAND_URL
from apps.conscious_assistant.live_voice_bridge import LiveSpeaker
from apps.conscious_assistant.live_voice_bridge import LiveVoiceBridge
from apps.conscious_assistant.live_voice_bridge import _LiveSession


class LiveVoiceBridgeTests(IsolatedAsyncioTestCase):
    """Run the session handshake, delegation, and callback logic without hardware."""

    async def asyncSetUp(self) -> None:
        """Mock the upstream transport and let the real reader consume queued events."""
        self.client = MagicMock(spec=ClientSession)
        self.socket = MagicMock(spec=ClientWebSocketResponse)
        self.socket.closed = False
        self.socket.__aiter__.side_effect = self._messages
        self.socket.send_json.side_effect = self._send
        self.client.ws_connect = AsyncMock(return_value=self.socket)
        response = MagicMock(spec=ClientResponse)
        response.json.return_value = {"session": {"id": "live_123"}, "transport": {"sdp": "answer"}}
        self.client.post.return_value.__aenter__.return_value = response
        self.messages: asyncio.Queue[Mock] = asyncio.Queue()
        self.user_input = Mock()
        self.heard = Mock()
        self.speech = Mock()
        self.status = Mock()
        self.closed = Mock()
        self.speaker = Mock(spec=LiveSpeaker)
        self.bridge = LiveVoiceBridge(
            "key",
            "gpt-live-1.1",
            "Risto",
            self.user_input,
            self.closed,
            on_heard=self.heard,
            on_speech=self.speech,
            on_status=self.status,
        )
        self.enterContext(patch("apps.conscious_assistant.live_voice_bridge.ClientSession", return_value=self.client))
        self.enterContext(patch("apps.conscious_assistant.live_voice_bridge.LiveSpeaker", return_value=self.speaker))
        self.enterContext(patch("apps.conscious_assistant.live_voice_bridge.TRANSCRIPT_SETTLE_SECONDS", 0))
        self.dispatch = self.enterContext(
            patch(
                "apps.conscious_assistant.live_voice_bridge.dispatch_agent_event",
                return_value=True,
            )
        )
        self.addAsyncCleanup(self.bridge._shutdown)

    async def _messages(self) -> AsyncIterator[Mock]:
        """Yield the same event envelopes as an aiohttp WebSocket."""
        while True:
            yield await self.messages.get()

    async def _send(self, payload: dict[str, Any]) -> None:
        """Acknowledge the session close so shutdown runs to completion."""
        if payload.get("type") == "session.close":
            self._receive({"type": "session.closed"})

    def _receive(self, event: dict[str, Any]) -> None:
        """Queue an event for the live sideband reader."""
        message = Mock(type=WSMsgType.TEXT)
        message.json.return_value = event
        self.messages.put_nowait(message)

    async def _attach(self, *args: Any, **kwargs: Any) -> ClientWebSocketResponse:
        """Hold the WebSocket attach so pending ownership can be tested."""
        self.attach_started.set()
        await self.finish_attach.wait()
        return self.socket

    async def _connect(self) -> _LiveSession:
        """Open the mocked session and return its loop-owned state."""
        await self.bridge._connect("browser", "offer")
        session = self.bridge._session
        assert session is not None
        return session

    def _appended(self) -> list[tuple[str, str | None, str]]:
        """Read context updates without depending on generated event IDs."""
        events = [call.args[0] for call in self.socket.send_json.await_args_list]
        return [
            (event.get("type"), event.get("delegation_id"), event.get("content"))
            for event in events
            if event.get("type", "").endswith(".append")
        ]

    async def _wait_for_dispatch(self, session: _LiveSession) -> None:
        """Wait for a provider handoff and its separate native dispatch."""
        if session.handoff is not None:
            await asyncio.wait_for(session.handoff, timeout=1)
        assert session.dispatch is not None
        await asyncio.wait_for(session.dispatch, timeout=1)

    @staticmethod
    def _fragment(event_id: str, start: int, end: int, text: str) -> dict[str, Any]:
        """Construct a timestamped user transcript delta."""
        return {
            "type": "session.input_transcript.delta",
            "event_id": event_id,
            "start_ms": start,
            "end_ms": end,
            "delta": text,
        }

    @staticmethod
    def _delegation(event_id: str, delegation_id: str, offset: int) -> dict[str, Any]:
        """Construct a client delegation, which contains no utterance text."""
        return {
            "type": "session.delegation.created",
            "event_id": event_id,
            "offset_ms": offset,
            "delegation": {"id": delegation_id, "type": "delegation", "target": "client"},
        }

    async def test_connect_attaches_sideband_before_answer_and_reserves_one_owner(self) -> None:
        """A second browser cannot open a session while sideband attachment waits."""
        self.attach_started = asyncio.Event()
        self.finish_attach = asyncio.Event()
        self.client.ws_connect.side_effect = self._attach
        connection = asyncio.create_task(self.bridge._connect("browser", "offer"))
        try:
            await asyncio.wait_for(self.attach_started.wait(), timeout=1)
            self.assertFalse(connection.done())
            self.assertFalse(self.bridge.is_active())
            self.assertIsNone(await self.bridge._connect("another browser", "another offer"))
        finally:
            self.finish_attach.set()
            answer = await asyncio.wait_for(connection, timeout=1)

        self.assertEqual(answer, {"session_id": "live_123", "sdp": "answer"})
        self.assertTrue(self.bridge.is_active())
        self.client.post.assert_called_once()
        request = self.client.post.call_args
        self.assertEqual(request.args, (LIVE_SESSIONS_URL,))
        payload = request.kwargs.get("json", {})
        self.assertEqual(payload.get("transport"), {"type": "webrtc", "sdp": "offer"})
        session_config = payload.get("session", {})
        self.assertEqual(session_config.get("delegation"), {"type": "client", "acknowledgement_delay_ms": 800})
        self.assertEqual(
            session_config.get("instructions"),
            "You are the voice of Risto, a robot dog. Use a warm, feminine voice with a light Scottish accent. "
            "Only conscious_agent can check the robot's camera. Speak when addressed or when the backend "
            "provides an announcement.\n\n"
            "You will get updates from the Thoughts, which reflect your thoughts.\n\n"
            "Backchannel policy: Listen quietly while people speak.\n\n"
            "Interruption policy: Yield promptly when interrupted and listen to the new request.\n\n"
            "Delegation policy:\n"
            "Backend tools:\n"
            "- conscious_agent: Your connected robot brain. It handles robot capabilities and actions, "
            "navigation and location, the robot's camera detections, memory, and substantive questions.\n"
            "If checking with conscious_agent takes a moment, you have the option to say something "
            "and then give the answer when the result comes back.",
        )
        self.client.ws_connect.assert_awaited_once_with(
            f"{LIVE_SIDEBAND_URL}/live_123/attach",
            headers={"Authorization": "Bearer key"},
            heartbeat=20,
        )

    async def test_failed_attach_releases_owner_and_client(self) -> None:
        """Failed initialization closes the HTTP client and permits a clean retry."""
        self.client.ws_connect.side_effect = ClientError("handshake rejected")
        with self.assertRaises(ClientError):
            await self.bridge._connect("browser", "offer")

        self.assertFalse(self.bridge.is_active())
        self.client.close.assert_awaited_once_with()
        self.closed.assert_not_called()
        self.client.ws_connect.side_effect = None
        self.assertIsNotNone(await self._connect())

    async def test_only_reflected_model_audio_reaches_the_server_speaker(self) -> None:
        """Play model PCM on the server while the browser retains microphone capture."""
        session = await self._connect()
        pcm = b"\x01\x00\xff\x7f"
        encoded = b64encode(pcm).decode("ascii")
        await self.bridge._handle_event(session, {"type": "session.input_audio.append", "audio": encoded})
        self.speaker.enqueue.assert_not_called()
        await self.bridge._handle_event(
            session, {"type": "session.output_audio.delta", "delta": encoded, "start_ms": 200, "end_ms": 400},
        )
        self.speaker.enqueue.assert_called_once_with(pcm, 200, 400)

        await self.bridge._interrupt("other-browser")
        self.speaker.interrupt.assert_not_called()
        await self.bridge._interrupt("browser")
        self.speaker.interrupt.assert_called_once_with()
        await self.bridge._disconnect("browser", session.session_id)
        self.speaker.close.assert_awaited_once_with()

    async def test_delegation_preserves_late_fragments_and_rejects_duplicates(self) -> None:
        """Join timestamped pieces exactly, even when the first words arrive last."""
        session = await self._connect()
        final = self._fragment("final", 500, 800, " kitchen?")
        delegation = self._delegation("delegate", "del_1", 900)
        await self.bridge._handle_event(session, final)
        await self.bridge._handle_event(session, delegation)
        await self.bridge._handle_event(session, self._fragment("first", 100, 500, "Where is the"))
        await self.bridge._handle_event(session, final)
        await self.bridge._handle_event(session, delegation)
        await self.bridge._handle_event(session, self._delegation("replayed", "del_1", 901))
        await self._wait_for_dispatch(session)

        self.user_input.assert_called_once_with("Where is the kitchen?")
        self.dispatch.assert_called_once_with(
            "Where is the kitchen?",
            source="user",
            request_id=session.request_id,
            previous_speech="",
            camera_question=False,
        )
        self.assertTrue(session.request_id)
        self.assertEqual(self._appended(), [])

        request_id = session.request_id
        self.assertEqual(await self.bridge._publish("It is down the hall.", request_id), "live")
        self.assertEqual(await self.bridge._publish("Duplicate callback", request_id), "discarded")
        self.assertEqual(self._appended()[-1], ("session.commentary.append", "del_1", "It is down the hall."))

    async def test_late_reply_is_discarded_after_interruption(self) -> None:
        """A newer human utterance or manual barge-in supersedes the outstanding reply."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("question", 100, 300, "Where are you?"))
        await self.bridge._handle_event(session, self._delegation("delegate", "del_1", 400))
        await self._wait_for_dispatch(session)
        first_request = session.request_id
        await self.bridge._handle_event(session, self._fragment("interruption", 700, 800, "Wait"))
        self.assertEqual(await self.bridge._publish("In the hall.", first_request), "discarded")

        typed_request = await self.bridge._begin_text_turn()
        self.assertTrue(typed_request)
        await self.bridge._interrupt("another browser")
        await self.bridge._interrupt("browser")
        self.assertEqual(await self.bridge._publish("Old answer", typed_request), "discarded")
        self.assertEqual(
            self._appended(),
            [
                ("session.instructions.append", None, "Yield the floor while a typed request is handled."),
                ("session.instructions.append", None, "Stop speaking now and listen."),
            ],
        )

    async def test_spoken_request_takes_precedence_over_a_slow_native_dispatch(self) -> None:
        """Let a newer camera fallback dispatch while an old native request is pending."""
        session = await self._connect()
        session.request_id = session.latest_request_id = "old-request"
        session.consumed_through_ms = session.reply_input_ms = 500
        old_dispatch = asyncio.create_task(asyncio.Event().wait())
        session.dispatch = old_dispatch
        with (
            patch("apps.conscious_assistant.live_voice_bridge.HEARD_SETTLE_SECONDS", 0),
            patch("apps.conscious_assistant.live_voice_bridge.HANDOFF_GRACE_SECONDS", 0),
        ):
            new_question = "What can you see?"
            await self.bridge._handle_event(session, self._fragment("new-turn", 750, 1300, new_question))
            await asyncio.wait_for(session.settle, timeout=1)
        await self._wait_for_dispatch(session)
        self.assertTrue(old_dispatch.cancelled())
        self.dispatch.assert_called_once_with(
            new_question, source="user", request_id=session.request_id, previous_speech="", camera_question=True,
        )
        self.assertEqual(await self.bridge._publish("Stale response", "old-request"), "discarded")
        self.speaker.interrupt.assert_called_once_with()

    async def test_old_delegation_cannot_cancel_the_newest_handoff(self) -> None:
        """Associate late provider events with media timestamps before replacing a request."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("older", 100, 400, "Where are you?"))
        await self.bridge._handle_event(session, self._fragment("newer", 2500, 2800, "Who do you see?"))
        await self.bridge._handle_event(session, self._delegation("new-handoff", "new", 2900))
        await self.bridge._handle_event(session, self._delegation("old-handoff", "old", 600))
        await self._wait_for_dispatch(session)
        self.dispatch.assert_called_once_with(
            "Who do you see?", source="user", request_id=session.request_id, previous_speech="", camera_question=True,
        )
        self.assertEqual(session.delegation_id, "new")

    async def test_manual_interrupt_discards_unclaimed_input_and_late_handoffs(self) -> None:
        """A request whose transcript is still settling cannot resurface after a mic interruption."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("first", 100, 500, "What can you see?"))
        settled = session.settle
        await self.bridge._interrupt("browser")
        await asyncio.gather(settled, return_exceptions=True)
        await self.bridge._handle_event(session, self._fragment("replay", 100, 500, "What can you see?"))
        await self.bridge._handle_event(session, self._delegation("late-delegate", "old", 600))
        self.assertIsNone(session.handoff)
        self.dispatch.assert_not_called()

    async def test_last_word_of_a_question_does_not_interrupt_early_reply_audio(self) -> None:
        """Play the entire reply when Live begins answering before the last word arrives."""
        session = await self._connect()
        pcm = b"\x01\x00"
        await self.bridge._handle_event(session, self._fragment("question", 13400, 13800, "What color is a ripe"))
        await self.bridge._handle_event(session, self._audio(pcm, 14000))
        await self.bridge._handle_event(session, self._fragment("last-word", 14200, 14400, " banana"))
        await self.bridge._handle_event(session, self._audio(pcm, 14200))
        await self.bridge._handle_event(session, self._fragment("question-mark", 14400, 14600, "?"))
        await self.bridge._handle_event(session, self._audio(pcm, 14400))

        self.speaker.interrupt.assert_not_called()
        self.assertEqual(
            [call.args for call in self.speaker.enqueue.call_args_list],
            [(pcm, 14000, 14200), (pcm, 14200, 14400), (pcm, 14400, 14600)],
        )

    async def test_late_word_does_not_supersede_an_active_native_request(self) -> None:
        """Keep its request ID if the last fragment of the same question arrives after delegation."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("question", 100, 500, "Where are you"))
        await self.bridge._handle_event(session, self._delegation("delegate", "nav", 550))
        await self._wait_for_dispatch(session)
        request_id = session.request_id

        await self.bridge._handle_event(session, self._fragment("tail", 1900, 2100, " right now?"))

        self.speaker.interrupt.assert_not_called()
        self.assertEqual(await self.bridge._publish("I'm at the charger.", request_id), "live")

    async def test_late_transcript_captured_before_playback_cannot_interrupt_it(self) -> None:
        """Use the beginning of voiced PCM when an earlier fragment is delivered late."""
        session = await self._connect()
        pcm = b"\x01\x00"
        await self.bridge._handle_event(session, self._audio(pcm, 3000))
        await self.bridge._handle_event(session, self._fragment("prior-input", 2200, 2400, "Previous question?"))
        await self.bridge._handle_event(session, self._audio(pcm, 3200))

        self.speaker.interrupt.assert_not_called()
        self.assertEqual(self.speaker.enqueue.call_count, 2)

    async def test_spoken_interruption_flushes_and_rejects_old_audio_until_quiet(self) -> None:
        """Speaking over a reply stops local playback, including packets delivered after the cutoff."""
        session = await self._connect()
        old, new = b"\x01\x00", b"\x02\x00"
        await self.bridge._handle_event(session, self._fragment("first-question", 100, 500, "Tell me a story"))
        await self.bridge._handle_event(session, self._audio(old, 2400))
        await self.bridge._handle_event(session, self._fragment("user", 2450, 2850, "What can you see?"))
        self.speaker.interrupt.assert_called_once_with()
        await self.bridge._handle_event(session, self._audio(old, 2600))
        await self.bridge._handle_event(session, self._audio(b"\x00\x00", 2800))
        await self.bridge._handle_event(session, self._audio(old, 2600))
        await self.bridge._handle_event(session, self._audio(new, 3000))
        self.assertEqual(
            [args.args for args in self.speaker.enqueue.call_args_list], [(old, 2400, 2600), (new, 3000, 3200)],
        )

    @staticmethod
    def _audio(pcm: bytes, start: int) -> dict[str, Any]:
        """Make one timestamped reflected audio frame for an interruption test."""
        return {
            "type": "session.output_audio.delta",
            "delta": b64encode(pcm).decode("ascii"),
            "start_ms": start,
            "end_ms": start + 200,
        }

    async def test_explicit_multilingual_handoff_recovers_missing_delegation_once(self) -> None:
        """A request naming the brain works without a provider delegation event."""
        session = await self._connect()
        text = "چک کن ببین conscious agent چه کارهایی می‌تونه بکنه"
        with (
            patch("apps.conscious_assistant.live_voice_bridge.HEARD_SETTLE_SECONDS", 0),
            patch("apps.conscious_assistant.live_voice_bridge.HANDOFF_GRACE_SECONDS", 0),
        ):
            await self.bridge._handle_event(session, self._fragment("question", 100, 500, text))
            await asyncio.wait_for(session.settle, timeout=1)
        await self._wait_for_dispatch(session)
        await self.bridge._handle_event(session, self._delegation("late", "late_del", 2100))

        self.heard.assert_called_once_with(text)
        self.user_input.assert_called_once_with(text)
        self.dispatch.assert_called_once_with(
            text, source="user", request_id=session.request_id, previous_speech="", camera_question=False,
        )
        self.assertEqual(await self.bridge._publish("I can navigate.", session.request_id), "live")
        self.assertEqual(self._appended(), [("session.commentary.append", "late_del", "I can navigate.")])

    async def test_camera_question_recovers_missing_delegation_and_uses_native_reply(self) -> None:
        """A leading camera question reaches the robot brain when the provider omits the handoff."""
        session = await self._connect()
        text = "But you don’t see anything right now, is that correct?"
        with (
            patch("apps.conscious_assistant.live_voice_bridge.HEARD_SETTLE_SECONDS", 0),
            patch("apps.conscious_assistant.live_voice_bridge.HANDOFF_GRACE_SECONDS", 0),
        ):
            await self.bridge._handle_event(session, self._fragment("question", 100, 500, text))
            await asyncio.wait_for(session.settle, timeout=1)
        await self._wait_for_dispatch(session)
        await self.bridge._handle_event(session, self._fragment("punctuation", 505, 510, "?"))

        self.user_input.assert_called_once_with(text)
        self.dispatch.assert_called_once_with(
            text, source="user", request_id=session.request_id, previous_speech="", camera_question=True,
        )
        answer = "The latest camera frame detected a person."
        self.assertEqual(await self.bridge._publish(answer, session.request_id), "live")
        self.assertEqual(
            self._appended(),
            [
                (
                    "session.instructions.append",
                    None,
                    "For the camera question just asked, give the answer when the verified result arrives.",
                ),
                ("session.commentary.append", None, answer),
            ],
        )

    async def test_camera_fallback_survives_a_late_confirmation_and_provider_handoff(self) -> None:
        """Keep one camera lookup when late transcript and delegation events complete the question."""
        session = await self._connect()
        text = "But you do not see anything right now"
        with (
            patch("apps.conscious_assistant.live_voice_bridge.HEARD_SETTLE_SECONDS", 0),
            patch("apps.conscious_assistant.live_voice_bridge.HANDOFF_GRACE_SECONDS", 0),
        ):
            await self.bridge._handle_event(session, self._fragment("question", 100, 500, text))
            await asyncio.wait_for(session.settle, timeout=1)
        await self._wait_for_dispatch(session)
        request_id = session.request_id
        for event_id, start, end, fragment in (
            ("tail-1", 900, 1050, ", is"),
            ("tail-2", 1050, 1200, " that"),
            ("tail-3", 1200, 1400, " correct"),
        ):
            await self.bridge._handle_event(session, self._fragment(event_id, start, end, fragment))
        await self.bridge._handle_event(session, self._delegation("late", "camera_delegate", 2000))

        self.dispatch.assert_called_once_with(
            text, source="user", request_id=request_id, previous_speech="", camera_question=True,
        )
        reply = "The camera detected one person."
        self.assertEqual(await self.bridge._publish(reply, request_id), "live")
        self.assertEqual(self._appended()[-1], ("session.commentary.append", "camera_delegate", reply))

    async def test_face_recognition_question_delegates_and_uses_the_native_name(self) -> None:
        """Route recognition to the same camera lookup and speak its answer back through Live."""
        session = await self._connect()
        text = "Do you recognize me?"
        await self.bridge._handle_event(session, self._fragment("question", 100, 500, text))
        await self.bridge._handle_event(session, self._delegation("handoff", "face_delegate", 600))
        await self._wait_for_dispatch(session)

        self.dispatch.assert_called_once_with(
            text, source="user", request_id=session.request_id, previous_speech="", camera_question=True,
        )
        reply = "The camera recognizes Avery."
        self.assertEqual(await self.bridge._publish(reply, session.request_id), "live")
        self.assertEqual(self._appended()[-1], ("session.commentary.append", "face_delegate", reply))

    def test_face_question_variants_have_a_camera_fallback(self) -> None:
        """Recognize visual identity requests without claiming unrelated uses of recognition."""
        for text in (
            "Who do you recognize?", "Who's that?", "Is Avery there?", "Can you see Avery?",
            "منو می‌شناسی؟", "کی جلوت هست؟", "آیا علی را می‌بینی؟",
        ):
            with self.subTest(text=text):
                self.assertTrue(self.bridge._is_visual_request(text))

        for text in ("Do you recognize this voice?", "Do you recognize this problem?", "اسم من یادت هست؟"):
            with self.subTest(text=text):
                self.assertFalse(self.bridge._is_visual_request(text))

    async def test_published_thoughts_are_silent_and_do_not_change_the_live_turn(self) -> None:
        """Keep authored thoughts available to Live without queuing speech or another tool call."""
        session = await self._connect()
        session.request_id = "active-turn"
        session.latest_request_id = "active-turn"
        session.delegation_id = "delegation"
        session.last_say = "Hello."
        text = "به‌روزرسانی دوربین " * 30 + "camera update"
        first_time = datetime(2026, 11, 15, 15, 0, 5, tzinfo=UTC)
        second_time = datetime(2026, 11, 15, 15, 0, 6, tzinfo=UTC)
        await asyncio.gather(
            self.bridge._share_thought(text, "active-turn", first_time),
            self.bridge._share_thought("Stale scene assessment.", "older-turn", second_time),
            self.bridge._share_thought("Navigation finished.", "", second_time),
        )

        current_turn = self._appended()[:-1]
        self.assertGreater(len(current_turn), 1)
        for kind, tag, context in current_turn:
            self.assertEqual((kind, tag), ("session.thinking.append", "delegation"))
            self.assertLess(len(context.encode("utf-8")), 500)
        first_prefix = "Thoughts update published at 2026-11-15T15:00:05.000+00:00: "
        shared_text = "".join(entry[2].removeprefix(first_prefix) for entry in current_turn)
        self.assertEqual(shared_text, text)
        self.assertEqual(
            self._appended()[-1],
            (
                "session.thinking.append",
                None,
                "Thoughts update published at 2026-11-15T15:00:06.000+00:00: Navigation finished.",
            ),
        )
        self.assertEqual(session.request_id, "active-turn")
        self.assertEqual(session.last_say, "Hello.")
        self.dispatch.assert_not_called()
        self.speech.assert_not_called()

    async def test_figurative_camera_words_do_not_dispatch(self) -> None:
        """Ordinary conversation about understanding stays in Live Voice."""
        session = await self._connect()
        with patch("apps.conscious_assistant.live_voice_bridge.HEARD_SETTLE_SECONDS", 0):
            await self.bridge._handle_event(session, self._fragment("question", 100, 500, "Do you see what I mean?"))
            await asyncio.wait_for(session.settle, timeout=1)
        self.dispatch.assert_not_called()
        self.assertEqual(self._appended(), [])

    async def test_small_talk_and_spoken_transcript_use_normal_ui(self) -> None:
        """Small talk goes straight to chat, with one bubble per span of assistant speech."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("hello", 100, 300, "Hi!"))
        for event_id, start, end, text in (
            ("reply1", 400, 500, "Hi"),
            ("reply2", 510, 600, " there!"),
            ("remark", 1700, 1900, "Welcome."),
        ):
            event = self._fragment(event_id, start, end, text)
            event.update({"type": "session.output_transcript.delta"})
            await self.bridge._handle_event(session, event)
        self.heard.assert_called_once_with("Hi!")
        self.user_input.assert_called_once_with("Hi!")
        self.dispatch.assert_not_called()
        first, second, third = [call.args for call in self.speech.call_args_list]
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(second[0], third[0])
        self.assertEqual([first[1], second[1], third[1]], ["Hi", "Hi there!", "Welcome."])

    async def test_sideband_reader_forwards_dispatch_failure_to_live(self) -> None:
        """An unavailable Neuro SAN endpoint is reported to the same delegation."""
        session = await self._connect()
        self.dispatch.return_value = False
        received = asyncio.Event()
        self.user_input.side_effect = lambda _text: received.set()
        self._receive(self._fragment("question", 100, 300, "Check the camera"))
        self._receive(self._delegation("delegate", "del_1", 400))
        await asyncio.wait_for(received.wait(), timeout=1)
        await self._wait_for_dispatch(session)

        self.user_input.assert_called_once_with("Check the camera")
        self.assertEqual(
            self._appended()[-1],
            (
                "session.commentary.append",
                "del_1",
                "I couldn't reach my robot brain just now.",
            ),
        )

    async def test_initiative_speech_does_not_promote_old_ambient_input_to_chat(self) -> None:
        """A later autonomous greeting keeps an earlier room conversation out of chat."""
        session = await self._connect()
        await self.bridge._handle_event(session, self._fragment("old", 100, 300, "Unaddressed room talk"))
        event = self._fragment("greeting", 8000, 8200, "Welcome to the lab!")
        event.update({"type": "session.output_transcript.delta"})
        await self.bridge._handle_event(session, event)
        self.user_input.assert_not_called()
        self.speech.assert_called_once_with(session.speech_id, "Welcome to the lab!")

    async def test_unsolicited_speech_has_no_delegation_and_can_fall_back(self) -> None:
        """Periodic and navigation updates share Live while connected or use local speech."""
        self.assertEqual(await self.bridge._publish("Hello!", ""), "fallback")
        await self._connect()
        self.assertEqual(await self.bridge._publish("Hello!", ""), "live")
        self.assertEqual(self._appended(), [("session.commentary.append", None, "Hello!")])

        self.socket.send_json.side_effect = ClientError("connection was lost")
        with self.assertLogs("apps.conscious_assistant.live_voice_bridge", level="ERROR"):
            self.assertEqual(await self.bridge._publish("I arrived.", ""), "fallback")

    async def test_disconnect_checks_ownership_and_closes_once(self) -> None:
        """Only the current owner and session can release the sideband and client."""
        session = await self._connect()
        await self.bridge._disconnect("another browser", "live_123")
        await self.bridge._disconnect("browser", "stale session")
        self.assertTrue(self.bridge.is_active())
        self.client.close.assert_not_awaited()

        await self.bridge._disconnect("browser", "live_123")
        self.assertFalse(self.bridge.is_active())
        assert session.reader is not None
        self.assertTrue(session.reader.done())
        self.socket.send_json.assert_awaited_once_with({"type": "session.close"})
        self.client.close.assert_awaited_once_with()
        self.closed.assert_called_once_with("browser", "live_123")
