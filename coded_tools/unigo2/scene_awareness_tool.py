"""Expose recent camera detections and visitor arrivals to the robot brain."""

from threading import Lock
from time import monotonic
from typing import Any

from neuro_san.interfaces.coded_tool import CodedTool

INITIATIVE_GREETING_ALLOWED = "initiative_greeting_allowed"


class SceneAwarenessTool(CodedTool):
    """Share the latest analyzed scene and offer each visitor greeting once."""

    _MAX_OBSERVATION_AGE_SECONDS = 45
    _MAX_ARRIVAL_AGE_SECONDS = 90
    _GREETING_COOLDOWN_SECONDS = 120
    _EMPTY_FRAMES_TO_LEAVE = 2

    # The observer thread and CodedTool instances share this state inside the native worker.
    _lock = Lock()
    _last_observed_at: float | None = None
    _entities: tuple[str, ...] = ()
    _recognized_names: tuple[str, ...] = ()
    _summary = ""
    _arrival_at: float | None = None
    _last_claimed_at: float | None = None
    _empty_frames = _EMPTY_FRAMES_TO_LEAVE

    @classmethod
    def record_observation(cls, observation: dict[str, Any], *, captured_at: float | None = None) -> None:
        """Record the analyzed scene and update the one-time visitor signal."""
        if observation.get("preview_only"):
            return
        observed_at = monotonic() if captured_at is None else captured_at
        entities = tuple(observation.get("objects", ()))
        faces = observation.get("faces") or ()
        recognized_names: list[str] = []
        for face in faces:
            name = face.get("name")
            if isinstance(name, str):
                name = name.strip()
                if name and name.casefold() != "unknown" and name not in recognized_names:
                    recognized_names.append(name)
        person_visible = "person" in entities or bool(faces)
        with cls._lock:
            if cls._last_observed_at is not None and observed_at < cls._last_observed_at:
                return
            cls._last_observed_at = observed_at
            cls._entities = entities
            cls._recognized_names = tuple(recognized_names)
            cls._summary = observation.get("summary", "")
            if person_visible:
                if cls._empty_frames >= cls._EMPTY_FRAMES_TO_LEAVE:
                    cls._arrival_at = observed_at
                cls._empty_frames = 0
            else:
                cls._empty_frames = min(cls._empty_frames + 1, cls._EMPTY_FRAMES_TO_LEAVE)
                if cls._empty_frames == cls._EMPTY_FRAMES_TO_LEAVE:
                    cls._arrival_at = None

    @classmethod
    def clear_observation(cls) -> None:
        """Discard cached awareness when the observer stops."""
        with cls._lock:
            cls._last_observed_at = None
            cls._entities = ()
            cls._recognized_names = ()
            cls._summary = ""
            cls._arrival_at = None
            cls._last_claimed_at = None
            cls._empty_frames = cls._EMPTY_FRAMES_TO_LEAVE

    async def async_invoke(self, args: dict[str, Any], sly_data: dict[str, Any]) -> dict[str, Any]:
        """Read current detections or claim an arrival for a scheduled Neuro SAN turn."""
        check = args.get("check")
        if check == "current_scene":
            return self._current_scene()
        if check != "new_visitor" or not self.is_scheduled_turn(sly_data):
            return {"new_person_detected": False}
        new_person_detected = self._claim_arrival()
        if new_person_detected:
            sly_data.update({INITIATIVE_GREETING_ALLOWED: True})
        return {"new_person_detected": new_person_detected}

    @classmethod
    def _current_scene(cls) -> dict[str, Any]:
        """Return fresh camera facts without consuming a greeting opportunity."""
        with cls._lock:
            if cls._last_observed_at is None:
                return {"available": False}
            age_seconds = monotonic() - cls._last_observed_at
            if age_seconds > cls._MAX_OBSERVATION_AGE_SECONDS:
                return {"available": False}
            return {
                "available": True,
                "age_seconds": round(age_seconds, 1),
                "person_visible": cls._empty_frames == 0,
                "entities": list(cls._entities),
                "recognized_names": list(cls._recognized_names),
                "summary": cls._summary,
            }

    @staticmethod
    def is_scheduled_turn(sly_data: dict[str, Any]) -> bool:
        """Recognize the system metadata attached by the local Neuro SAN scheduler."""
        metadata = (sly_data or {}).get("request_metadata")
        return isinstance(metadata, dict) and metadata.get("user_id") == "system"

    @classmethod
    def _claim_arrival(cls) -> bool:
        """Consume new presence once while the person is visible and the camera is fresh."""
        with cls._lock:
            now = monotonic()
            if (
                cls._empty_frames != 0
                or cls._last_observed_at is None
                or now - cls._last_observed_at > cls._MAX_OBSERVATION_AGE_SECONDS
                or cls._arrival_at is None
                or now - cls._arrival_at > cls._MAX_ARRIVAL_AGE_SECONDS
                or (cls._last_claimed_at is not None and now - cls._last_claimed_at < cls._GREETING_COOLDOWN_SECONDS)
            ):
                return False
            cls._arrival_at = None
            cls._last_claimed_at = now
            return True
