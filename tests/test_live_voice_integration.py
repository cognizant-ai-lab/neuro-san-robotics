"""Exercise the Flask and Neuro SAN boundaries of Live voice without external services."""

import os
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from apps.conscious_assistant import interface_flask
from apps.conscious_assistant.live_voice_bridge import LiveVoiceBridge
from coded_tools.unigo2 import agent_events
from coded_tools.unigo2.nav_planner import NavPlannerTool
from coded_tools.unigo2.robot_macros import RobotMacros
from coded_tools.unigo2.scene_awareness_tool import INITIATIVE_GREETING_ALLOWED
from coded_tools.unigo2.ui_output import UiOutputTool
from coded_tools.unigo2.voice_reply_middleware import VoiceReplyMiddleware


class LiveVoiceRoutesTests(unittest.TestCase):
    """Control the Live speaker through the real UI routes and Socket.IO handlers."""

    def setUp(self) -> None:
        """Connect a browser and substitute the provider-facing bridge."""
        self.bridge = MagicMock(spec=LiveVoiceBridge)
        self.bridge.is_active.return_value = True
        self.enterContext(patch.object(interface_flask, "live_voice", self.bridge))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "CONSCIOUS_UI_EVENT_TOKEN": "token"}))
        self.http = interface_flask.app.test_client()
        self.browser = interface_flask.socketio.test_client(interface_flask.app, namespace="/chat")
        self.owner = interface_flask.socketio.server.manager.sid_from_eio_sid(self.browser.eio_sid, "/chat")
        self.headers = {"Origin": "http://localhost"}
        self.addCleanup(self.browser.disconnect, namespace="/chat")

    def test_live_session_requires_same_origin_and_connected_owner(self) -> None:
        """Only the connected sender can negotiate a same-origin microphone session."""
        self.bridge.connect.return_value = {"session_id": "live_1", "sdp": "answer"}
        offer = {"sdp": "offer", "socket_id": self.owner}
        with patch.object(interface_flask, "cancel_speech") as cancel:
            self.assertEqual(self.http.post("/api/live/session", json=offer).status_code, 403)
            self.assertEqual(
                self.http.post(
                    "/api/live/session",
                    json={**offer, "socket_id": "missing"},
                    headers=self.headers,
                ).status_code,
                403,
            )
            response = self.http.post("/api/live/session", json=offer, headers=self.headers)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.get_json(), {"session_id": "live_1", "sdp": "answer"})
        self.bridge.connect.assert_called_once_with(self.owner, "offer")
        cancel.assert_called_once()
        response = self.http.delete(
            "/api/live/session",
            json={"socket_id": self.owner, "session_id": "live_1"},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 204)
        self.bridge.disconnect.assert_called_once_with(self.owner, "live_1")

    def test_agent_output_routes_to_live_or_local_tts_without_duplicates(self) -> None:
        """Keep navigation and initiative announcements independent of user request IDs."""
        self.bridge.publish.side_effect = ["live", "fallback"]
        self.bridge.is_current_turn.return_value = False
        token = {"X-Conscious-Bridge-Token": "token"}
        with patch.object(interface_flask, "enqueue_speech") as enqueue:
            first = self.http.post("/api/agent-output", json={"say": "Hi!", "source": "initiative"}, headers=token)
            stale = self.http.post(
                "/api/agent-output",
                json={"say": "Old reply", "thought": "Old thought", "voice_request_id": "old"},
                headers=token,
            )
            navigation = self.http.post(
                "/api/agent-output",
                json={"say": "I arrived.", "source": "navigation"},
                headers=token,
            )
        self.assertEqual([r.status_code for r in (first, stale, navigation)], [200, 200, 200])
        self.bridge.publish.assert_any_call("Hi!", "", initiative=True)
        self.bridge.publish.assert_any_call("I arrived.", "", initiative=False)
        self.assertEqual(self.bridge.publish.call_count, 2)
        self.bridge.share_thought.assert_not_called()
        enqueue.assert_called_once_with("I arrived.", emit_to_ui=True)
        entries = self.browser.get_received(namespace="/chat")
        self.assertFalse({"update_speech", "update_thoughts"} & {entry.get("name") for entry in entries})

    def test_live_transcripts_and_native_thoughts_use_the_existing_channels(self) -> None:
        """Subscribers receive words heard, words spoken, and native UI callbacks."""
        self.browser.get_received(namespace="/chat")
        interface_flask._emit_live_heard("Hello")
        interface_flask._emit_live_user_input("Hello")
        interface_flask._emit_live_speech("utterance-1", "Hi there")
        response = self.http.post(
            "/api/agent-output",
            json={"thought": "A short status update.", "observation": {"image_url": "/api/observation/latest.jpg"}},
            headers={"X-Conscious-Bridge-Token": "token"},
        )
        self.assertEqual(response.status_code, 200)
        self.bridge.share_thought.assert_called_once_with("A short status update.", "")
        self.bridge.publish.assert_not_called()
        events = self.browser.get_received(namespace="/chat")
        self.assertEqual(
            [(event.get("name"), event.get("args")) for event in events],
            [
                ("ambient_transcript", [{"data": "Hello"}]),
                ("update_user_input", [{"data": "Hello"}]),
                ("live_speech", [{"id": "utterance-1", "data": "Hi there"}]),
                ("update_thoughts", [{"data": "A short status update."}]),
                ("update_observation", [{"image_url": "/api/observation/latest.jpg"}]),
            ],
        )

    def test_live_capture_excludes_legacy_ambient_and_manual_barge_in_has_owner(self) -> None:
        """A second ambient recorder cannot submit duplicate speech during Live voice."""
        with patch.object(interface_flask, "queue_agent_event") as queue:
            self.browser.emit("ambient_transcript", {"data": "Stop"}, namespace="/chat")
        queue.assert_not_called()
        self.browser.emit("barge_in", {"confirmed": True}, namespace="/chat")
        self.bridge.interrupt.assert_called_once_with(self.owner)

    def test_typed_turn_uses_live_request_id(self) -> None:
        """Text and voice share the same speaker without duplicate acknowledgments."""
        self.bridge.begin_text_turn.return_value = "typed-turn"
        with (
            patch.object(interface_flask, "ACKNOWLEDGE_USER_INPUT", True),
            patch.object(interface_flask, "cancel_speech"),
            patch.object(interface_flask, "enqueue_speech") as enqueue,
            patch.object(interface_flask, "dispatch_agent_event", return_value=True) as dispatch,
            patch.object(interface_flask.socketio, "start_background_task", side_effect=lambda target: target()),
        ):
            self.browser.emit("user_input", {"data": "Check your location"}, namespace="/chat")
        dispatch.assert_called_once_with("Check your location", source="user", request_id="typed-turn")
        enqueue.assert_not_called()


class LiveEventCorrelationTests(unittest.IsolatedAsyncioTestCase):
    """Verify a request ID travels through event dispatch and real presentation tools."""

    async def test_ui_output_publishes_native_request_id(self) -> None:
        """A delayed tool result remains associated with the originating voice turn."""
        with patch.object(agent_events, "_post_json") as post:
            self.assertTrue(agent_events.dispatch_agent_event("Go to the kitchen", source="user", request_id="turn"))
            event = post.call_args.args[1]
            result = await UiOutputTool().async_invoke({"say": "On my way"}, event.get("sly_data", {}))
        self.assertIn("Output delivered", result)
        output = post.call_args.args[1]
        self.assertEqual(output.get("voice_request_id"), "turn")
        self.assertEqual(output.get("say"), "On my way")

    async def test_plain_native_answer_reaches_live_through_the_fallback(self) -> None:
        """An event can return a final answer without remembering to call ui_output."""
        context = {"voice_request_id": "turn"}
        messages = [HumanMessage(content="What can you do?"), AIMessage(content="I can help you navigate.")]
        with patch.object(agent_events, "_post_json") as post:
            await VoiceReplyMiddleware(context).aafter_agent({"messages": messages}, Runtime())
        post.assert_called_once()
        self.assertEqual(post.call_args.args[1].get("say"), "I can help you navigate.")
        self.assertEqual(post.call_args.args[1].get("voice_request_id"), "turn")

    async def test_fallback_stays_silent_after_explicit_speech_or_on_background_events(self) -> None:
        """Only an unanswered, correlated user request can use the plain answer as speech."""
        context = {"voice_request_id": "turn"}
        state = {"messages": [AIMessage(content="This should not be read twice.")]}
        with patch.object(agent_events, "_post_json") as post:
            await UiOutputTool().async_invoke({"say": "I can help you navigate."}, context)
            await VoiceReplyMiddleware(context).aafter_agent(state, Runtime())
            await VoiceReplyMiddleware({}).aafter_agent(state, Runtime())
        post.assert_called_once()

    async def test_navigation_status_uses_the_same_request_id_for_its_direct_announcement(self) -> None:
        """The authoritative nav status can bypass ui_output and still reach the right delegation."""
        nav = MagicMock()
        nav.get_status_summary.return_value = "I am at the desk."
        with (
            patch("coded_tools.unigo2.nav_core.NavCore.get_instance", return_value=nav),
            patch("coded_tools.unigo2.nav_core.NavCore.set_status_callback"),
            patch.object(agent_events, "_post_json") as post,
        ):
            await NavPlannerTool().async_invoke({"command": "status"}, {"voice_request_id": "turn"})
        payload = post.call_args.args[1]
        self.assertEqual(payload.get("voice_request_id"), "turn")
        self.assertEqual(payload.get("source"), "navigation")

    async def test_cron_greeting_requires_one_fresh_scene_claim(self) -> None:
        """Only a qualified scheduled turn can publish an unsolicited greeting."""
        context = {"request_metadata": {"user_id": "system"}}
        tool = UiOutputTool()
        with patch.object(agent_events, "_post_json") as post:
            await tool.async_invoke({"say": "Hello!"}, context)
            post.assert_not_called()
            context.update({INITIATIVE_GREETING_ALLOWED: True})
            await tool.async_invoke({"say": "Hello!"}, context)
            await tool.async_invoke({"say": "Hello again!"}, context)
        post.assert_called_once()
        payload = post.call_args.args[1]
        self.assertEqual(payload.get("source"), "initiative")
        self.assertNotIn("voice_request_id", payload)

    async def test_scheduled_turn_cannot_call_motion_controllers(self) -> None:
        """A periodic greeting remains harmless even if the model selects a movement tool."""
        context = {"request_metadata": {"user_id": "system"}}
        with (
            patch("coded_tools.unigo2.nav_core.NavCore.get_instance") as nav,
            patch.object(RobotMacros, "_execute") as execute,
        ):
            await NavPlannerTool().async_invoke({"command": "navigate_to", "target": "kitchen"}, context)
            await RobotMacros().async_invoke({"action": "stand_up"}, context)
        nav.assert_not_called()
        execute.assert_not_called()
