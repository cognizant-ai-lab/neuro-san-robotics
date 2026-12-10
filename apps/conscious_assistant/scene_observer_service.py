"""Periodically publish camera observations without involving an LLM agent."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any
from typing import Optional

from apps.conscious_assistant.scene_observer import CameraFrame
from apps.conscious_assistant.scene_observer import SceneObserver
from coded_tools.unigo2.agent_events import publish_observation
from coded_tools.unigo2.agent_events import queue_agent_event
from coded_tools.unigo2.scene_awareness_tool import SceneAwarenessTool


class SceneObserverService:
    """Capture scenes on a fixed interval and forward their metadata to the agent."""

    def __init__(
        self,
        *,
        observer: Optional[SceneObserver] = None,
        interval_seconds: float = 15.0,
    ):
        self._observer = observer or SceneObserver()
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._analysis_ready = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._analysis_thread: threading.Thread | None = None
        self._publish_lock = threading.Lock()
        self._latest_frame: CameraFrame | None = None

    def capture_once(self) -> bool:
        """Capture, publish, and forward one observation when available."""
        frame = self._observer.capture_frame()
        if frame is None or self._stop_event.is_set():
            return False

        snapshot = self._observer.analyze_frame(frame)
        if self._stop_event.is_set():
            return False
        observation = self._observer.retain_frame(frame, snapshot)
        # A preview without detections is valid for the UI but cannot establish an empty room.
        if not observation.get("preview_only"):
            self._forward_detections(observation, captured_at=frame.captured_monotonic)
        publish_observation(observation)
        return True

    @staticmethod
    def _forward_detections(observation: dict[str, Any], *, captured_at: float) -> None:
        """Feed scene awareness and Neuro SAN only after successful inference."""
        SceneAwarenessTool.record_observation(observation, captured_at=captured_at)
        event = json.dumps(
            {
                "summary": observation.get("summary", "No detections"),
                "entities": observation.get("objects", []),
            },
            separators=(",", ":"),
        )
        queue_agent_event(event, source="observation")

    def start(self) -> None:
        """Start the worker and let it publish a preview before the first analysis."""
        if not self._observer.enabled:
            logging.info("Scene observer disabled (CONSCIOUS_ENABLE_SCENE_OBSERVER)")
            return
        if not self._observer.available():
            logging.warning("Native camera capture is unavailable; check the OpenCV installation")
            return
        if any(thread and thread.is_alive() for thread in (self._capture_thread, self._analysis_thread)):
            return
        self._stop_event.clear()
        self._analysis_ready.clear()
        self._latest_frame = None
        self._capture_thread = threading.Thread(target=self._run_capture, name="scene-capture", daemon=True)
        self._analysis_thread = threading.Thread(target=self._run_analysis, name="scene-analysis", daemon=True)
        self._analysis_thread.start()
        self._capture_thread.start()

    def _run_capture(self) -> None:
        """Publish fresh camera images on the capture cadence, even if inference stalls."""
        while not self._stop_event.is_set():
            try:
                frame = self._observer.capture_frame()
                if frame is not None and not self._stop_event.is_set():
                    self._publish_preview(frame)
            except Exception:  # Keep backend failures from ending the worker.
                logging.exception("Could not publish the camera preview")
            if self._stop_event.wait(self._interval_seconds):
                return

    def _publish_preview(self, frame: CameraFrame) -> None:
        """Retain the raw JPEG and replace any stale frame waiting for analysis."""
        with self._publish_lock:
            publish_observation(self._observer.retain_frame(frame))
            # Coalesce work to the newest frame if the current analysis has not finished.
            self._latest_frame = frame
            self._analysis_ready.set()

    def _run_analysis(self) -> None:
        """Analyze one frame at a time without owning or locking the camera."""
        while not self._stop_event.is_set():
            self._analysis_ready.wait()
            with self._publish_lock:
                self._analysis_ready.clear()
                frame = self._latest_frame
            if self._stop_event.is_set() or frame is None:
                return
            try:
                snapshot = self._observer.analyze_frame(frame)
                if snapshot is not None:
                    self._publish_analysis(frame, snapshot)
            except Exception:  # Keep backend failures from ending the worker.
                logging.exception("Could not publish scene analysis")

    def _publish_analysis(self, frame: CameraFrame, snapshot: dict[str, Any]) -> None:
        """Forward fresh detections and keep the latest displayed capture from moving backward."""
        with self._publish_lock:
            if self._stop_event.is_set() or time.monotonic() - frame.captured_monotonic >= 2 * self._interval_seconds:
                return
            observation = self._observer.describe_scene(snapshot)
            if observation.get("preview_only"):
                return
            is_latest = frame is self._latest_frame
            if is_latest:
                observation = self._observer.retain_frame(frame, snapshot)
            self._forward_detections(observation, captured_at=frame.captured_monotonic)
            if is_latest:
                publish_observation(observation)

    def stop(self) -> None:
        """Stop future captures and release camera resources."""
        self._stop_event.set()
        self._analysis_ready.set()
        for thread in (self._capture_thread, self._analysis_thread):
            if thread and thread is not threading.current_thread():
                thread.join(timeout=2.0)
        SceneAwarenessTool.clear_observation()
        self._observer.cleanup()
