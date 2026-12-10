import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock
from unittest.mock import patch

import cv2
import numpy as np

from apps.conscious_assistant import interface_flask
from apps.conscious_assistant.scene_observer import SceneObserver
from apps.conscious_assistant.scene_observer import REPO_ROOT
from apps.conscious_assistant.scene_observer import _resolve_repo_relative_path
from apps.conscious_assistant.scene_observer import build_scene_input
from apps.conscious_assistant.scene_observer import observation_signature
from apps.conscious_assistant.scene_observer import summarize_observed_entities
from apps.conscious_assistant.scene_observer import summarize_observed_objects
from apps.conscious_assistant import scene_observer_service


class _VisionCtorResult:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.yolo = object()


class SceneObserverTests(unittest.TestCase):
    def test_startup_preview_reaches_a_joining_browser_before_inference(self) -> None:
        """Serve the native JPEG even if its first publish happened before Flask started."""
        observer = SceneObserver(enabled=True)
        service = scene_observer_service.SceneObserverService(observer=observer)
        camera = MagicMock()
        camera.read.return_value = True, np.full((16, 16, 3), 128, dtype=np.uint8)

        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch("apps.conscious_assistant.scene_observer.open_camera", return_value=(camera, {})),
            patch.object(scene_observer_service, "publish_observation", return_value=False) as publish,
            patch.object(scene_observer_service, "queue_agent_event") as queue_event,
            patch.object(observer, "_ensure_vision") as ensure_vision,
            patch.object(service._stop_event, "wait", return_value=True),
            patch.object(interface_flask, "latest_observation", None),
            patch.object(interface_flask, "live_voice", None),
        ):
            observer.image_dir = Path(temporary_directory)
            observer.image_path = observer.image_dir / "latest_observation.jpg"
            with patch.object(interface_flask, "scene_image_path", observer.latest_image_path()):
                service._run_capture()
                browser = interface_flask.socketio.test_client(interface_flask.app, namespace="/chat")
                try:
                    events = browser.get_received(namespace="/chat")
                    event, = (item for item in events if item.get("name") == "update_observation")
                    payload, = event.get("args")
                    with interface_flask.app.test_client().get(payload.get("image_url")) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.mimetype, "image/jpeg")
                        self.assertEqual(response.data[:2], b"\xff\xd8")
                finally:
                    browser.disconnect(namespace="/chat")
        publish.assert_called_once()
        preview = publish.call_args.args[0]
        self.assertTrue(preview.get("preview_only"))
        self.assertEqual(preview.get("summary"), "Camera preview")
        ensure_vision.assert_not_called()
        queue_event.assert_not_called()

    def test_startup_preview_ignores_a_frame_from_before_flask_started(self) -> None:
        """Avoid showing a saved camera frame from a previous run."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            image = Path(temporary_directory) / "latest_observation.jpg"
            image.touch()
            with (
                patch.object(interface_flask, "scene_image_path", image),
                patch.object(interface_flask, "_camera_session_started_ns", image.stat().st_mtime_ns + 1),
            ):
                self.assertIsNone(interface_flask._startup_camera_preview())

    def test_live_mode_enables_local_laptop_observer_with_explicit_opt_out(self) -> None:
        """Desktop Live mode can use the server host webcam and respects explicit disablement."""
        with (
            patch("apps.conscious_assistant.scene_observer.sys.platform", "darwin"),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertFalse(SceneObserver().enabled)
            os.environ.update({"CONSCIOUS_LIVE_VOICE": "1"})
            self.assertTrue(SceneObserver().enabled)
            os.environ.update({"CONSCIOUS_ENABLE_SCENE_OBSERVER": "0"})
            self.assertFalse(SceneObserver().enabled)

    def test_live_mode_previews_host_camera_when_scene_analysis_is_unavailable(self) -> None:
        """Save a readable JPEG and publish it without feeding a false empty observation to the agent."""
        observer = SceneObserver(enabled=True)
        service = scene_observer_service.SceneObserverService(observer=observer)
        frame = np.ones((16, 16, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.read.return_value = True, frame
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch("apps.conscious_assistant.scene_observer.VisionCore", None),
            patch("apps.conscious_assistant.scene_observer.open_camera", return_value=(camera, {})),
            patch.object(scene_observer_service, "publish_observation", return_value=True) as publish,
            patch.object(scene_observer_service, "queue_agent_event") as queue_event,
            patch.object(scene_observer_service.SceneAwarenessTool, "record_observation") as record,
            self.assertLogs(level="WARNING"),
        ):
            observer.image_dir = Path(temporary_directory)
            observer.image_path = observer.image_dir / "latest_observation.jpg"

            self.assertTrue(service.capture_once())
            self.assertEqual(observer.latest_image_path().read_bytes()[:2], b"\xff\xd8")

            observation = publish.call_args.args[0]
            client = interface_flask.app.test_client()
            with (
                patch.dict(os.environ, {"CONSCIOUS_UI_EVENT_TOKEN": "camera-test-token"}),
                patch.object(interface_flask, "latest_observation", None),
                patch.object(interface_flask, "scene_image_path", observer.latest_image_path()),
                patch.object(interface_flask.socketio, "emit") as emit,
            ):
                callback = client.post(
                    "/api/agent-output",
                    json={"observation": observation},
                    headers={"X-Conscious-Bridge-Token": "camera-test-token"},
                )
                self.assertEqual(callback.status_code, 200)
                emit.assert_called_once_with("update_observation", observation, namespace="/chat")
                with client.get(observation.get("image_url")) as image:
                    self.assertEqual(image.status_code, 200)
                    self.assertEqual(image.mimetype, "image/jpeg")
                    self.assertEqual(image.data, observer.latest_image_path().read_bytes())

        self.assertTrue(observation.get("preview_only"))
        self.assertEqual(observation.get("summary"), "Camera preview")
        self.assertTrue(observation.get("image_url").startswith("/api/observation/latest.jpg?t="))
        queue_event.assert_not_called()
        record.assert_not_called()

    def test_failed_scene_analysis_still_writes_camera_preview(self) -> None:
        """A runtime inference failure still leaves the webcam frame visible."""
        observer = SceneObserver(enabled=True)
        frame = np.ones((16, 16, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.read.return_value = True, frame
        with (
            patch.object(observer, "_ensure_vision", return_value=object()),
            patch("apps.conscious_assistant.scene_observer.open_camera", return_value=(camera, {})),
            patch("apps.conscious_assistant.scene_observer.detect_frame_snapshot", side_effect=RuntimeError("test")),
            patch.object(observer, "_write_latest_image", return_value=123456789) as write,
            self.assertLogs(level="ERROR"),
        ):
            observation = observer.observe()

        self.assertTrue(observation.get("preview_only"))
        self.assertIs(write.call_args.args[0], frame)

    def test_camera_refreshes_while_inference_is_blocked(self) -> None:
        """Keep publishing nonblack previews, then show fresh analysis when the model resumes."""
        observer = SceneObserver(enabled=True)
        service = scene_observer_service.SceneObserverService(observer=observer, interval_seconds=0.10)
        black = np.zeros((16, 16, 3), dtype=np.uint8)
        usable = np.full((16, 16, 3), 128, dtype=np.uint8)
        camera = MagicMock()
        camera.read.side_effect = [(True, black)] * 3 + [(True, usable)] * 100
        model_started = Event()
        resume_model = Event()
        previews_received = Event()
        analysis_received = Event()
        preview_urls = set()
        first_preview_intensities = []

        # Worker callbacks synchronize the test without relying on an inference sleep duration.
        def analyze(frame: np.ndarray, _vision: object, **_options: object) -> dict[str, object]:
            """Hold model work until the browser has multiple raw previews to load."""
            model_started.set()
            if not resume_model.wait(timeout=4):
                raise TimeoutError("Test did not release scene analysis")
            return {
                "annotated": frame,
                "results": {"summary": "Objects: 1 person(s)", "objects": [{"class_name": "person"}]},
            }

        def publish(observation: dict[str, object]) -> bool:
            """Track separate raw JPEG URLs and signal an analyzed update."""
            if observation.get("preview_only"):
                if not preview_urls:
                    image = observer.latest_image_path().read_bytes()
                    decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                    first_preview_intensities.append(int(decoded.max()))
                preview_urls.add(observation.get("image_url"))
                if len(preview_urls) >= 3:
                    previews_received.set()
            else:
                analysis_received.set()
            return True

        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch("apps.conscious_assistant.scene_observer.open_camera", return_value=(camera, {})),
            patch("apps.conscious_assistant.scene_observer.detect_frame_snapshot", side_effect=analyze),
            patch.object(observer, "_ensure_vision", return_value=object()),
            patch.object(scene_observer_service, "publish_observation", side_effect=publish),
            patch.object(scene_observer_service, "queue_agent_event") as queue_event,
            patch.object(scene_observer_service.SceneAwarenessTool, "record_observation") as record,
        ):
            observer.image_dir = Path(temporary_directory)
            observer.image_path = observer.image_dir / "latest.jpg"
            service.start()
            try:
                self.assertTrue(model_started.wait(timeout=2))
                self.assertTrue(previews_received.wait(timeout=2))
                record.assert_not_called()
                queue_event.assert_not_called()
                self.assertEqual(first_preview_intensities, [128])

                resume_model.set()
                self.assertTrue(analysis_received.wait(timeout=2))
            finally:
                resume_model.set()
                service.stop()
        self.assertEqual(json.loads(queue_event.call_args.args[0]).get("entities"), ["person"])

    def test_scene_observer_prefers_realsense_but_allows_robot_camera_fallback(self):
        capture = MagicMock()
        capture.isOpened.return_value = True
        with patch.dict(
            os.environ,
            {"GO2_CAMERA_SOURCE": "unitree:eth0"},
            clear=True,
        ):
            observer = SceneObserver(enabled=True)

        with patch(
            "apps.conscious_assistant.scene_observer.open_camera",
            return_value=(
                capture,
                {"description": "Intel RealSense color camera", "backend": "V4L2"},
            ),
        ) as camera:
            self.assertTrue(observer._ensure_camera())

        self.assertIsNone(observer.camera_source)
        camera.assert_called_once_with(
            camera_source=None,
            verbose=False,
            allow_fallbacks=True,
        )

    def test_observer_service_forwards_successful_capture_as_agent_event(self):
        observation = {
            "summary": "Recognized: Alice",
            "objects": ["Alice", "chair"],
            "faces": [{"name": "Alice"}],
        }
        observer = MagicMock(enabled=True)
        frame = MagicMock(captured_monotonic=100.0)
        observer.capture_frame.return_value = frame
        observer.retain_frame.return_value = observation
        service = scene_observer_service.SceneObserverService(observer=observer)

        with (
            patch.object(scene_observer_service, "publish_observation", return_value=True) as publish,
            patch.object(scene_observer_service, "queue_agent_event") as queue_event,
            patch.object(scene_observer_service.SceneAwarenessTool, "record_observation") as record,
        ):
            captured = service.capture_once()

        record.assert_called_once_with(observation, captured_at=100.0)
        publish.assert_called_once_with(observation)
        event_text = queue_event.call_args.args[0]
        self.assertEqual(queue_event.call_args.kwargs, {"source": "observation"})
        self.assertEqual(
            json.loads(event_text),
            {"summary": "Recognized: Alice", "entities": ["Alice", "chair"]},
        )
        self.assertTrue(captured)

    def test_resolve_repo_relative_path_uses_repo_copy_when_present(self):
        resolved = _resolve_repo_relative_path("requirements.txt")

        self.assertEqual(resolved, str(REPO_ROOT / "requirements.txt"))

    def test_summarize_observed_objects_deduplicates_and_sorts(self):
        objects = [
            {"class_name": "chair", "confidence": 0.33},
            {"class_name": "person", "confidence": 0.95},
            {"class_name": "chair", "confidence": 0.72},
        ]

        self.assertEqual(
            summarize_observed_objects(objects),
            ["person", "chair"],
        )

    def test_build_scene_input_uses_saw_lines(self):
        payload = build_scene_input("[04:20:00pm]", ["person", "chair"])

        self.assertEqual(
            payload,
            "\n[04:20:00pm] user: [Silence]\n[04:20:00pm] saw: person\n[04:20:00pm] saw: chair",
        )

    def test_observation_signature_returns_stable_object_tuple(self):
        signature = observation_signature(
            {
                "objects": ["Alice", "chair", "Alice", " "],
                "summary": "Objects: 1 chair(s) | Recognized: Alice",
            }
        )

        self.assertEqual(signature, ("Alice", "chair", "Alice"))

    def test_observation_signature_handles_missing_observation(self):
        self.assertEqual(observation_signature(None), ())

    def test_summarize_observed_entities_prefers_known_face_names_over_person(self):
        results = {
            "objects": [
                {"class_name": "person", "confidence": 0.95},
                {"class_name": "chair", "confidence": 0.60},
            ],
            "faces": [
                {"name": "Alice", "confidence": 0.88, "bbox": [1, 2, 3, 4]},
            ],
        }

        self.assertEqual(
            summarize_observed_entities(results),
            ["Alice", "chair"],
        )

    def test_ensure_vision_uses_shared_defaults_helper(self):
        observer = SceneObserver(enabled=True)
        captured_kwargs = {}

        def fake_defaults(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "yolo_model": kwargs["yolo_model"],
                "face_model": kwargs["face_model"],
                "face_db_path": kwargs["face_db_path"],
                "use_tensorrt": False,
                "confidence_threshold": 0.60,
                "iou_threshold": 0.45,
                "input_size": 256,
                "half_precision": False,
            }

        with (
            patch.dict(os.environ, {"VISION_YOLO_MODEL": "yolov8n.pt"}),
            patch(
                "apps.conscious_assistant.scene_observer._resolve_repo_relative_path",
                return_value=str(REPO_ROOT / "yolov8n.pt"),
            ),
            patch("apps.conscious_assistant.scene_observer.cv2", object()),
            patch("apps.conscious_assistant.scene_observer.detect_frame_snapshot", object()),
            patch("apps.conscious_assistant.scene_observer.open_camera", object()),
            patch("apps.conscious_assistant.scene_observer.get_default_vision_core_settings", side_effect=fake_defaults),
            patch("apps.conscious_assistant.scene_observer.VisionCore", side_effect=lambda **kwargs: _VisionCtorResult(**kwargs)) as ctor,
        ):
            vision = observer._ensure_vision()

        self.assertIsNotNone(vision)
        self.assertEqual(
            captured_kwargs,
            {
                "yolo_model": str(REPO_ROOT / "yolov8n.pt"),
                "face_model": "Facenet",
                "face_db_path": str(REPO_ROOT / "face_database"),
            },
        )
        ctor.assert_called_once()

    def test_observe_returns_latest_image_payload_from_shared_snapshot_helper(self):
        observer = SceneObserver(public_image_url="/api/observation/latest.jpg", enabled=True)
        frame = np.ones((16, 16, 3), dtype=np.uint8)
        vision = object()
        results = {
            "objects": [
                {"class_name": "chair", "confidence": 0.40, "bbox": [1, 1, 5, 5]},
                {"class_name": "person", "confidence": 0.91, "bbox": [0, 0, 10, 10]},
                {"class_name": "chair", "confidence": 0.70, "bbox": [2, 2, 6, 6]},
            ],
            "faces": [
                {"name": "Alice", "confidence": 0.82, "bbox": [0, 0, 4, 4]},
            ],
            "summary": "Objects: 1 person(s), 1 chair(s) | Recognized: Alice",
        }

        observer._capture = MagicMock()
        observer._capture.read.return_value = (True, frame)

        with patch.object(observer, "_ensure_vision", return_value=vision):
            with patch.object(observer, "_ensure_camera", return_value=True):
                with patch(
                    "apps.conscious_assistant.scene_observer.detect_frame_snapshot",
                    return_value={"frame": frame, "results": results, "annotated": frame},
                ) as snapshot_helper:
                    with patch.object(observer, "_write_latest_image", return_value=123456789):
                        observation = observer.observe()

        snapshot_helper.assert_called_once_with(
            frame,
            vision,
            enable_face_recognition=True,
        )
        self.assertEqual(observation["objects"], ["Alice", "chair"])
        self.assertEqual(observation["summary"], "Objects: 1 person(s), 1 chair(s) | Recognized: Alice")
        self.assertEqual(observation["faces"], results["faces"])
        self.assertFalse(observation.get("preview_only"))
        self.assertEqual(
            observation["image_url"],
            "/api/observation/latest.jpg?t=123456789",
        )
        self.assertTrue(observation["timestamp"].startswith("["))

    def test_observe_releases_capture_when_frames_stay_black(self) -> None:
        """Reopen a camera that accepted a read but never provided usable pixels."""
        observer = SceneObserver(enabled=True)
        fake_capture = MagicMock()
        fake_capture.read.return_value = True, np.zeros((16, 16, 3), dtype=np.uint8)

        with (
            patch("apps.conscious_assistant.scene_observer.open_camera", return_value=(fake_capture, {})),
            patch("apps.conscious_assistant.scene_observer.FRAME_RETRY_COUNT", 3),
            patch("apps.conscious_assistant.scene_observer.FRAME_RETRY_DELAY_SECONDS", 0),
            self.assertLogs(level="WARNING"),
        ):
            observation = observer.observe()

        self.assertIsNone(observation)
        self.assertEqual(fake_capture.read.call_count, 3)
        fake_capture.release.assert_called_once_with()
        self.assertIsNone(observer._capture)

    def test_initialize_eagerly_loads_vision_backend(self):
        observer = SceneObserver(enabled=True)

        with patch.object(observer, "_ensure_vision", return_value=object()) as ensure_vision:
            with patch.object(observer, "_ensure_camera") as ensure_camera:
                initialized = observer.initialize()

        self.assertTrue(initialized)
        ensure_vision.assert_called_once()
        ensure_camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
