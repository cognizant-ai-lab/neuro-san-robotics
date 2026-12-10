import unittest
import os
import tempfile
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import call
from unittest.mock import patch

from neuro_san.internals.run_context.langchain.core.langchain_openai_function_tool import LangChainOpenAIFunctionTool
from neuro_san.interfaces.coded_tool import CodedTool
from pyhocon import ConfigFactory

from coded_tools.unigo2 import agent_events
from coded_tools.unigo2.robot_macros import RobotMacros
from apps.conscious_assistant import agent_runtime


ROOT = Path(__file__).resolve().parents[1]


class NativeEventRuntimeTests(unittest.TestCase):

    def test_only_terminal_navigation_updates_wake_agent(self):
        source = (ROOT / "coded_tools/unigo2/nav_planner.py").read_text()
        self.assertIn("route_navigation_status", source)
        event_source = (ROOT / "coded_tools/unigo2/agent_events.py").read_text()
        self.assertIn('"I arrived at "', event_source)
        # source= marks this as authoritative so a barge-in cannot silence it.
        self.assertIn(
            'publish_ui_output(thought=text, say=text, source="navigation")',
            event_source,
        )
        self.assertIn('queue_agent_event(text, source="navigation")', event_source)

    def test_flask_is_not_an_agent_scheduler(self):
        source = (ROOT / "apps" / "conscious_assistant" / "interface_flask.py").read_text()

        self.assertNotIn("conscious_thinking_process", source)
        self.assertNotIn("conscious_thinker", source)
        self.assertNotIn("StreamingInputProcessor", source)
        self.assertIn("dispatch_agent_event(user_input, source=\"user\")", source)

    def test_agent_output_is_an_explicit_tool_boundary(self):
        source = (ROOT / "registries" / "conscious_agent.hocon").read_text()

        self.assertIn('"invocation": "event"', source)
        self.assertIn('"ui_output"', source)
        self.assertNotIn('"scene_observer"', source)
        self.assertIn("only content that appears in the Thoughts pane", source)
        self.assertIn("Call ui_output at most once per event turn", source)
        self.assertIn("Never call ui_output with both fields empty", source)
        self.assertIn('"required": ["thought", "say", "heard"]', source)

    def test_navigation_has_one_event_aware_agent_tool(self):
        source = (ROOT / "registries" / "conscious_agent.hocon").read_text()

        self.assertIn('"name": "nav_planner"', source)
        self.assertNotIn('"name": "nav_status"', source)
        self.assertIn("Treat those events as authoritative", source)
        self.assertIn("call nav_planner with command `status` before answering", source)
        self.assertIn("Do not call set_location in response", source)
        self.assertIn("You must use command 'status'", source)

    def test_internal_events_are_not_treated_as_user_speech(self):
        source = (ROOT / "registries" / "conscious_agent.hocon").read_text()

        self.assertIn("Only `user:` is guaranteed to be direct input", source)
        self.assertIn("`observation:`", source)
        self.assertIn("For `observation:` and `system:` events, never use the `say` field", source)

    def test_ambient_speech_is_sent_to_the_agent_without_a_prefilter(self):
        source = (ROOT / "registries" / "conscious_agent.hocon").read_text()
        interface_source = (ROOT / "apps" / "conscious_assistant" / "interface_flask.py").read_text()

        self.assertIn("`ambient:` is an automatic transcription", source)
        self.assertIn("remain completely silent", source)
        self.assertIn("only the relevant addressed speech", source)
        self.assertIn('queue_agent_event(transcript, source="ambient")', interface_source)
        self.assertNotIn("ambient_llm_filter", interface_source)

    def test_ambient_audio_uses_a_persistent_realtime_stream(self):
        interface_source = (
            ROOT / "apps" / "conscious_assistant" / "interface_flask.py"
        ).read_text()
        browser_source = (
            ROOT / "apps" / "conscious_assistant" / "templates" / "index.html"
        ).read_text()

        self.assertIn('/api/realtime/transcription-token', interface_source)
        self.assertIn("new RTCPeerConnection()", browser_source)
        self.assertIn("conversation.item.input_audio_transcription.completed", browser_source)
        self.assertNotIn("AMBIENT_CHUNK_MS", browser_source)
        self.assertNotIn("ambientRecorder", browser_source)

    def test_raw_ambient_speech_is_thought_only_until_the_agent_responds(self):
        interface_source = (
            ROOT / "apps" / "conscious_assistant" / "interface_flask.py"
        ).read_text()
        browser_source = (
            ROOT / "apps" / "conscious_assistant" / "templates" / "index.html"
        ).read_text()

        self.assertIn("'assistant-thoughts'", browser_source)
        self.assertIn("'Heard: ' + data.data", browser_source)
        self.assertIn('payload.get("heard", "")', interface_source)
        self.assertIn('"update_user_input", {"data": heard.strip()}', interface_source)

    def test_scene_observer_is_a_native_python_service(self):
        server_source = (ROOT / "apps" / "conscious_assistant" / "native_server.py").read_text()
        manifest_source = (ROOT / "registries" / "manifest.hocon").read_text()

        self.assertIn("SceneObserverService", server_source)
        self.assertIn("observer_service.start()", server_source)
        self.assertIn("observer_service.stop()", server_source)
        self.assertNotIn("scene_observer_agent", manifest_source)

    def test_manifest_schedules_native_initiative_turns(self) -> None:
        """Wake only the conscious agent every 15 seconds."""
        manifest = ConfigFactory.parse_file(str(ROOT / "registries" / "manifest.hocon")).as_plain_ordered_dict()
        initiative, = manifest.get("conscious_agent.hocon").get("periodic").get("interactions")
        self.assertEqual(initiative.get("cron_schedule"), "*/15 * * * * *")
        self.assertTrue(initiative.get("second_at_beginning"))
        self.assertTrue(initiative.get("text").startswith("initiative: "))
        self.assertEqual(initiative.get("metadata"), {"user_id": "system"})
        self.assertIsNone(manifest.get("unigo2.hocon").get("periodic"))

    def test_native_event_turns_have_bounded_execution(self):
        source = (ROOT / "registries" / "conscious_agent.hocon").read_text()

        self.assertIn('"max_steps": 12', source)
        self.assertIn('"max_execution_seconds": 60', source)

    def test_network_tool_schemas_are_accepted_by_the_native_runtime(self) -> None:
        """Validate each tool before a bad schema can break every acknowledged event."""
        network = ConfigFactory.parse_file(str(ROOT / "registries" / "conscious_agent.hocon"))
        for spec in network.as_plain_ordered_dict().get("tools", []):
            function = spec.get("function")
            if function:
                name = spec.get("name")
                with self.subTest(tool=name):
                    LangChainOpenAIFunctionTool.verify_function_json({**function, "name": name})

    def test_robot_tools_use_package_paths_importable_by_the_native_process(self) -> None:
        """The native process can load its tools without a shell PYTHONPATH export."""
        for registry in ("conscious_agent.hocon", "unigo2.hocon"):
            network = ConfigFactory.parse_file(str(ROOT / "registries" / registry))
            for spec in network.as_plain_ordered_dict().get("tools", []):
                path = spec.get("class")
                if path:
                    with self.subTest(registry=registry, path=path):
                        module, class_name = path.rsplit(".", 1)
                        self.assertTrue(module.startswith("coded_tools."))
                        self.assertTrue(issubclass(getattr(import_module(module), class_name), CodedTool))

    def test_dispatch_agent_event_posts_a_minimal_event(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            awareness_file = str(Path(temporary_directory) / "awareness.json")
            with (
                patch.dict(
                    os.environ,
                    {"CONSCIOUS_NAVIGATION_AWARENESS_FILE": awareness_file},
                ),
                patch.object(agent_events, "_post_json") as post,
            ):
                self.assertTrue(agent_events.dispatch_agent_event("go home", source="user"))

        endpoint, payload = post.call_args.args[:2]
        self.assertIn("/conscious_agent/streaming_chat", endpoint)
        self.assertEqual(payload["user_message"]["text"], "user: go home")
        self.assertEqual(payload["chat_filter"]["chat_filter_type"], "MINIMAL")

    def test_camera_question_intent_reaches_the_native_event(self) -> None:
        """Preserve the spoken words and tell the native agent to use its camera lookup."""
        text = "But you do not see anything right now"
        with (
            patch.object(agent_events, "_post_json") as post,
            patch.object(agent_events, "latest_navigation_awareness", return_value=""),
        ):
            self.assertTrue(agent_events.dispatch_agent_event(text, source="user", camera_question=True))

        event_text = post.call_args.args[1].get("user_message").get("text")
        self.assertEqual(event_text.splitlines()[0], f"user: {text}")
        self.assertIn('Call scene_awareness with check "current_scene"', event_text)

    def test_navigation_awareness_is_added_to_later_minimal_user_turns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            awareness_file = str(Path(temporary_directory) / "awareness.json")
            with (
                patch.dict(
                    os.environ,
                    {"CONSCIOUS_NAVIGATION_AWARENESS_FILE": awareness_file},
                ),
                patch.object(agent_events, "_post_json") as post,
            ):
                agent_events.dispatch_agent_event(
                    "I arrived at kitchen.",
                    source="navigation",
                )
                agent_events.dispatch_agent_event(
                    "where are you?",
                    source="user",
                )

        payload = post.call_args.args[1]
        self.assertEqual(
            payload["user_message"]["text"],
            "user: where are you?\n"
            "system: Current navigation awareness (authoritative): "
            "I arrived at kitchen.",
        )

    def test_stale_navigation_awareness_is_not_added_to_user_turns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            awareness_file = Path(temporary_directory) / "awareness.json"
            awareness_file.write_text(
                '{"text": "I arrived at kitchen.", "updated_at": 1}',
                encoding="utf-8",
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "CONSCIOUS_NAVIGATION_AWARENESS_FILE": str(awareness_file),
                        "CONSCIOUS_NAVIGATION_AWARENESS_MAX_AGE_SECONDS": "1",
                    },
                ),
                patch.object(agent_events, "_post_json") as post,
            ):
                agent_events.dispatch_agent_event("where are you?", source="user")

        payload = post.call_args.args[1]
        self.assertEqual(payload["user_message"]["text"], "user: where are you?")

    def test_navigation_events_are_queued_off_the_control_loop(self):
        with patch.object(agent_events._EVENT_DISPATCHER, "submit") as submit:
            agent_events.queue_agent_event("waypoint reached", source="navigation")

        submit.assert_called_once_with(
            agent_events.dispatch_agent_event,
            "waypoint reached",
            source="navigation",
        )

    def test_background_events_keep_only_the_latest_pending_update_per_source(self) -> None:
        """Coalesce camera and ambient slots independently and preserve explicit events."""
        with (
            patch.object(agent_events, "_PENDING_BY_SOURCE", {}),
            patch.object(agent_events._EVENT_DISPATCHER, "submit") as submit,
            patch.object(agent_events, "dispatch_agent_event") as dispatch,
        ):
            agent_events.queue_agent_event("Earlier view", source="observation")
            agent_events.queue_agent_event("Earlier transcript", source="ambient")
            agent_events.queue_agent_event("First question", source="user")
            agent_events.queue_agent_event("First waypoint", source="navigation")
            agent_events.queue_agent_event("Latest view", source="observation")
            agent_events.queue_agent_event("Latest transcript", source="ambient")
            agent_events.queue_agent_event("Second question", source="user")
            agent_events.queue_agent_event("Second waypoint", source="navigation")

            self.assertEqual(submit.call_count, 6)
            for worker_call in submit.call_args_list:
                function, *args = worker_call.args
                function(*args, **worker_call.kwargs)

        self.assertEqual(
            dispatch.call_args_list,
            [
                call("Latest view", source="observation"),
                call("Latest transcript", source="ambient"),
                call("First question", source="user"),
                call("First waypoint", source="navigation"),
                call("Second question", source="user"),
                call("Second waypoint", source="navigation"),
            ],
        )

    def test_event_bridge_consumes_the_full_native_acknowledgement(self):
        response = MagicMock()
        opener = MagicMock()
        opener.__enter__.return_value = response
        with patch.object(agent_events, "urlopen", return_value=opener):
            agent_events._post_json("http://127.0.0.1:8188/event", {"event": "wake"})

        response.read.assert_called_once_with()

    def test_event_bridge_accepts_only_loopback_self_signed_tls(self):
        response = MagicMock()
        opener = MagicMock()
        opener.__enter__.return_value = response
        with patch.object(agent_events, "urlopen", return_value=opener) as post:
            agent_events._post_json("https://127.0.0.1:5001/event", {"event": "wake"})

        self.assertIn("context", post.call_args.kwargs)
        self.assertIsNone(agent_events._local_ssl_context("https://example.com/event"))

    def test_native_event_runtime_requires_event_continuation_release(self):
        with patch.object(agent_runtime, "version", return_value="0.6.48"):
            with self.assertRaisesRegex(RuntimeError, "native event continuation"):
                agent_runtime._require_native_event_support()

        with patch.object(agent_runtime, "version", return_value="0.6.76"):
            agent_runtime._require_native_event_support()

    def test_interface_has_no_agent_input_queue(self):
        source = (ROOT / "apps" / "conscious_assistant" / "interface_flask.py").read_text()
        self.assertNotIn("user_input_queue", source)
        self.assertNotIn("THINKING_INTERVAL", source)

    def test_microphone_stays_open_while_the_robot_speaks(self):
        source = (ROOT / "apps" / "conscious_assistant" / "templates" / "index.html").read_text()

        # Muting the capture track during playback is what made barge-in
        # impossible; the server-side self-echo filter replaces it.
        self.assertIn("function isVoiceInputLocked()", source)
        self.assertNotIn("return isSpeaking;", source)
        self.assertNotIn("setAmbientCapturePaused", source)
        self.assertIn("track.enabled = true;", source)

    def test_voice_activity_triggers_a_barge_in(self):
        source = (ROOT / "apps" / "conscious_assistant" / "templates" / "index.html").read_text()

        # Raw VAD is the fast path: it fires long before a transcript exists.
        self.assertIn("input_audio_buffer.speech_started", source)
        self.assertIn("socket.emit('barge_in', {})", source)
        # Holding the mic is unambiguous, so it cancels outright.
        self.assertIn("socket.emit('barge_in', {confirmed: true})", source)

    def test_ambient_listening_starts_by_default(self):
        source = (ROOT / "apps" / "conscious_assistant" / "templates" / "index.html").read_text()

        self.assertIn("AMBIENT_AUTOSTART = true", source)
        self.assertIn("startAmbientListening({silent: true})", source)

    def test_flask_owns_the_native_ui_callback_url(self):
        source = (ROOT / "apps" / "conscious_assistant" / "interface_flask.py").read_text()

        self.assertIn('os.environ["CONSCIOUS_UI_EVENT_ENDPOINT"] = _ui_event_endpoint()', source)
        self.assertIn("TLS_CERT = tls_certs.cert_path()", source)
        self.assertNotIn('CERT = "/home/unitree/certs/cert.pem"', source)

    def test_robot_actions_execute_in_the_native_agent_process(self):
        class FakeGo2:
            available = True

            def stop_move(self):
                self.stopped = True

        fake_go2 = FakeGo2()
        with patch("coded_tools.unigo2.robot_macros.Go2Macros", return_value=fake_go2):
            result = RobotMacros._execute("stop_move", {})

        self.assertTrue(fake_go2.stopped)
        self.assertEqual(result, "Action 'stop_move' completed successfully")


if __name__ == "__main__":
    unittest.main()
