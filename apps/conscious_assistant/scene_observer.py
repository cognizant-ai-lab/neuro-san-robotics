from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray

try:
    import cv2
except ImportError:  # pragma: no cover - exercised in runtime environments
    cv2 = None

try:
    from coded_tools.unigo2.vision_core import (
        VisionCore,
        detect_frame_snapshot,
        get_default_vision_core_settings,
        open_camera,
    )
except ImportError as exc:  # pragma: no cover - exercised in runtime environments
    VisionCore = None
    detect_frame_snapshot = None
    get_default_vision_core_settings = None
    open_camera = None
    _VISION_IMPORT_ERROR = exc
else:
    _VISION_IMPORT_ERROR = None


REPO_ROOT = Path(__file__).resolve().parents[2]
FRAME_RETRY_COUNT = 25
FRAME_RETRY_DELAY_SECONDS = 0.05


@dataclass(frozen=True)
class CameraFrame:
    """A camera image and its capture time on the display and elapsed-time clocks."""

    pixels: ndarray
    captured_at: datetime
    captured_monotonic: float


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse common boolean environment variable values."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_repo_relative_path(path_text: str) -> str:
    """
    Resolve model/resource paths relative to the repo root when not absolute.

    The standalone vision script is typically run from the repo root, but the
    Flask app may be launched from elsewhere. Using an absolute path keeps both
    entrypoints aligned.
    """
    path = Path(path_text)
    if path.is_absolute():
        return str(path)

    repo_candidate = REPO_ROOT / path
    if repo_candidate.exists():
        return str(repo_candidate)

    return str(path)


def summarize_observed_objects(objects: List[Dict[str, Any]]) -> List[str]:
    """
    Convert raw detection dictionaries into de-duplicated object names.

    Keeps the highest-confidence score per class and sorts classes by confidence
    so the most salient scene items are listed first.
    """
    ranked_objects: Dict[str, float] = {}
    for detected_object in objects:
        class_name = detected_object.get("class_name")
        if not class_name:
            continue
        confidence = float(detected_object.get("confidence", 0.0))
        ranked_objects[class_name] = max(confidence, ranked_objects.get(class_name, 0.0))

    return [
        class_name
        for class_name, _ in sorted(
            ranked_objects.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def summarize_observed_entities(results: Dict[str, Any]) -> List[str]:
    """
    Combine recognized face names with object labels for agent/UI consumption.

    When a known face is recognized, prefer the person's name over the generic
    `person` object label so downstream consumers can refer to the person.
    """
    object_names = summarize_observed_objects(results.get("objects", []))
    known_face_names = []
    for face in results.get("faces", []):
        face_name = str(face.get("name", "")).strip()
        if face_name and face_name != "Unknown" and face_name not in known_face_names:
            known_face_names.append(face_name)

    if known_face_names:
        object_names = [name for name in object_names if name != "person"]

    return known_face_names + object_names


def build_scene_input(timestamp: str, object_names: List[str]) -> Optional[str]:
    """Build the agent input payload for a silent observation interval."""
    if not object_names:
        return None

    lines = [f"{timestamp} user: [Silence]"]
    lines.extend(f"{timestamp} saw: {object_name}" for object_name in object_names)
    return "\n" + "\n".join(lines)


def observation_signature(observation: Optional[Dict[str, Any]]) -> tuple[str, ...]:
    """
    Normalize an observation into a stable signature for duplicate suppression.

    Repeated identical scene labels should not wake the top agent every interval,
    but the camera UI should still be free to refresh the latest image.
    """
    if not observation:
        return ()

    return tuple(
        str(object_name).strip()
        for object_name in observation.get("objects", [])
        if str(object_name).strip()
    )


class SceneObserver:
    """
    Captures a single scene observation on demand and keeps only the latest JPEG.

    The saved file is overwritten atomically in a temp directory so the web UI can
    show the latest scene without accumulating files on disk.
    """

    def __init__(
        self,
        *,
        camera_source: Optional[str] = None,
        public_image_url: str = "/api/observation/latest.jpg",
        enabled: Optional[bool] = None,
    ) -> None:
        """Configure the native camera, allowing an explicit operator override."""
        self.enabled = (
            _env_flag(
                "CONSCIOUS_ENABLE_SCENE_OBSERVER",
                default=sys.platform.startswith("linux") or _env_flag("CONSCIOUS_LIVE_VOICE"),
            )
            if enabled is None
            else enabled
        )
        self.camera_source = (
            camera_source
            or os.environ.get("VISION_CAMERA_SOURCE")
        )
        self.public_image_url = public_image_url
        self.image_dir = Path(tempfile.gettempdir()) / "neuro_san_conscious_assistant"
        self.image_path = self.image_dir / "latest_observation.jpg"
        self._capture = None
        self._vision = None
        self._lock = threading.Lock()
        self._vision_lock = threading.Lock()
        self._last_observation: Optional[Dict[str, Any]] = None
        self._vision_unavailable = False

    def available(self) -> bool:
        """Return whether native camera capture is available in this environment."""
        return self.enabled and open_camera is not None and cv2 is not None

    def _ensure_vision(self) -> Optional[VisionCore]:
        """Initialize optional scene analysis once per observer."""
        if self._vision is not None:
            return self._vision

        if self._vision_unavailable:
            return None
        if VisionCore is None or detect_frame_snapshot is None or get_default_vision_core_settings is None:
            logging.warning(
                "Scene analysis unavailable; showing camera preview only. Import error: %s",
                _VISION_IMPORT_ERROR,
            )
            self._vision_unavailable = True
            return None

        yolo_model = _resolve_repo_relative_path(
            os.environ.get("VISION_YOLO_MODEL", "yolov8n.pt")
        )
        settings = get_default_vision_core_settings(
            yolo_model=yolo_model,
            face_model="Facenet",
            face_db_path=str(REPO_ROOT / "face_database"),
        )

        try:
            vision = VisionCore(**settings)
        except (ImportError, OSError, RuntimeError, ValueError):  # pragma: no cover - backend-dependent
            logging.exception("Scene analysis failed to initialize; showing camera preview only")
            self._vision_unavailable = True
            return None

        if getattr(vision, "yolo", None) is None:
            logging.warning("YOLO model unavailable at %s; showing camera preview only", yolo_model)
            self._vision_unavailable = True
            return None

        self._vision = vision
        return self._vision

    def _ensure_camera(self) -> bool:
        if self._capture is not None and self._capture.isOpened():
            return True

        if open_camera is None:
            return False

        capture, camera_info = open_camera(
            camera_source=self.camera_source,
            verbose=False,
            allow_fallbacks=True,
        )
        if capture is None:
            logging.warning(
                "Scene observer could not open a camera. Attempts: %s",
                camera_info.get("attempts", []),
            )
            if sys.platform == "darwin":
                logging.warning("Allow the app launching Python to use the camera in macOS Privacy & Security settings")
            return False

        self._capture = capture
        logging.info(
            "Scene observer connected to %s via %s",
            camera_info.get("description"),
            camera_info.get("backend"),
        )
        return True

    def initialize(self, *, connect_camera: bool = False) -> bool:
        """
        Eagerly initialize the observer so heavy imports can happen on the main thread.

        The native observer service invokes captures periodically. On some deployments,
        importing the YOLO stack from that worker thread is less reliable than doing
        it once during startup.
        """
        if not self.available():
            return False

        with self._vision_lock:
            self._ensure_vision()
        if not connect_camera:
            return True
        with self._lock:
            return self._ensure_camera()

    def _write_latest_image(self, frame: ndarray) -> int:
        """Atomically replace the JPEG after OpenCV successfully encodes it."""
        self.image_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.image_path.with_suffix(".tmp.jpg")
        if not cv2.imwrite(str(tmp_path), frame):
            raise OSError(f"Could not encode camera preview to {tmp_path}")
        os.replace(tmp_path, self.image_path)
        return int(time.time() * 1000)

    def latest_image_path(self) -> Path:
        """Expose the latest retained image path for Flask routes."""
        return self.image_path

    def latest_observation(self) -> Optional[Dict[str, Any]]:
        """Return the latest saved observation payload, if one exists."""
        with self._lock:
            if self._last_observation is None or not self.image_path.exists():
                return None
            return dict(self._last_observation)

    def preview(self) -> dict[str, Any] | None:
        """Capture and retain a JPEG without loading the scene analysis models."""
        frame = self.capture_frame()
        return self.retain_frame(frame) if frame is not None else None

    def capture_frame(self) -> CameraFrame | None:
        """Read a usable frame without waiting for detection or face recognition."""
        if not self.available():
            return None
        with self._lock:
            try:
                if not self._ensure_camera():
                    return None
                for attempt in range(FRAME_RETRY_COUNT):
                    received, pixels = self._capture.read()
                    # AVFoundation can open successfully before it delivers the first exposed frame.
                    if received and pixels is not None and pixels.any():
                        return CameraFrame(pixels, datetime.now(), time.monotonic())
                    if attempt + 1 < FRAME_RETRY_COUNT:
                        time.sleep(FRAME_RETRY_DELAY_SECONDS)
                logging.warning("Camera returned no usable frame after %d reads; will reopen it", FRAME_RETRY_COUNT)
            except cv2.error:
                logging.exception("OpenCV could not read from the camera; will reopen it")
            self._release_capture()
        return None

    def observe(self) -> Optional[Dict[str, Any]]:
        """Capture, analyze, and retain a single frame for synchronous callers."""
        frame = self.capture_frame()
        if frame is None:
            return None
        return self.retain_frame(frame, self.analyze_frame(frame))

    def analyze_frame(self, frame: CameraFrame) -> dict[str, Any] | None:
        """Analyze captured pixels without reading or locking the camera."""
        with self._vision_lock:
            vision = self._ensure_vision()
            if vision is None:
                return None
            try:
                return detect_frame_snapshot(frame.pixels, vision, enable_face_recognition=True)
            except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
                logging.exception("Scene analysis failed; camera previews will continue")
                return None

    def retain_frame(self, frame: CameraFrame, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        """Save the raw or annotated JPEG with the time its pixels were captured."""
        snapshot = snapshot or {}
        pixels = snapshot.get("annotated", frame.pixels)
        observation = self.describe_scene(snapshot)
        with self._lock:
            updated_at_ms = self._write_latest_image(pixels)
            observation.update({
                "image_url": f"{self.public_image_url}?t={updated_at_ms}",
                "timestamp": frame.captured_at.strftime("[%I:%M:%S%p]").lower(),
            })
            logging.info("Scene observer snapshot summary: %s", observation.get("summary"))
            self._last_observation = observation
            return dict(observation)

    @staticmethod
    def describe_scene(snapshot: dict[str, Any]) -> dict[str, Any]:
        """Describe detections without altering the latest camera image."""
        results = snapshot.get("results", {})
        return {
            "summary": results.get("summary", "Camera preview"),
            "objects": summarize_observed_entities(results),
            "faces": results.get("faces", []),
            "preview_only": not results,
        }

    def _release_capture(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:  # pragma: no cover - hardware/runtime-dependent
                logging.exception("Failed to release SceneObserver camera")
            finally:
                self._capture = None

    def cleanup(self, timeout_s: float = 2.0) -> None:
        """Release resources and remove the retained image."""
        acquired = self._lock.acquire(timeout=timeout_s)
        if not acquired:
            logging.warning("Scene observer cleanup skipped because camera is busy")
            return

        try:
            self._release_capture()
            if self.image_path.exists():
                try:
                    self.image_path.unlink()
                except OSError:  # pragma: no cover - filesystem-dependent
                    logging.exception("Failed to delete latest observation image")
            self._last_observation = None
        finally:
            self._lock.release()
