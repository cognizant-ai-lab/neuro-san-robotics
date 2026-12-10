"""Test the camera facts offered to user and scheduled conversation turns."""

from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from coded_tools.unigo2.scene_awareness_tool import INITIATIVE_GREETING_ALLOWED
from coded_tools.unigo2.scene_awareness_tool import SceneAwarenessTool


class SceneAwarenessToolTests(IsolatedAsyncioTestCase):
    """Exercise the same shared cache used by the native observer and tool."""

    def setUp(self) -> None:
        """Reset awareness and use a deterministic monotonic clock."""
        SceneAwarenessTool.clear_observation()
        self.addCleanup(SceneAwarenessTool.clear_observation)
        self.clock = self.enterContext(patch("coded_tools.unigo2.scene_awareness_tool.monotonic"))
        self.clock.return_value = 100.0

    async def _has_arrival(self, user_id: str = "system") -> bool:
        """Read the greeting signal as a new coded-tool invocation."""
        result = await SceneAwarenessTool().async_invoke(
            {"check": "new_visitor"}, {"request_metadata": {"user_id": user_id}},
        )
        return bool(result.get("new_person_detected"))

    async def _current_scene(self) -> dict[str, Any]:
        """Read camera facts in a fresh user turn."""
        return await SceneAwarenessTool().async_invoke({"check": "current_scene"}, {})

    async def test_current_scene_uses_capture_time_without_consuming_a_greeting(self) -> None:
        """Include recent counts, entity names, and presence on every read."""
        SceneAwarenessTool.record_observation(
            {"objects": ["Alice", "chair"], "faces": [{"name": "Alice"}], "summary": "Objects: 2 person(s)"},
            captured_at=88.0,
        )
        expected = {
            "available": True,
            "age_seconds": 12.0,
            "person_visible": True,
            "entities": ["Alice", "chair"],
            "recognized_names": ["Alice"],
            "summary": "Objects: 2 person(s)",
        }
        self.assertEqual(await self._current_scene(), expected)
        self.assertEqual(await self._current_scene(), expected)
        self.assertTrue(await self._has_arrival())
        self.assertEqual(await self._current_scene(), expected)

    async def test_current_scene_distinguishes_empty_from_missing_and_stale(self) -> None:
        """An analyzed empty frame and unavailable analysis mean different things."""
        self.assertEqual(await self._current_scene(), {"available": False})
        SceneAwarenessTool.record_observation({"objects": [], "summary": "No detections"}, captured_at=70.0)
        self.assertEqual(
            await self._current_scene(),
            {
                "available": True,
                "age_seconds": 30.0,
                "person_visible": False,
                "entities": [],
                "recognized_names": [],
                "summary": "No detections",
            },
        )
        self.clock.return_value += 16.0
        self.assertEqual(await self._current_scene(), {"available": False})

    async def test_previews_and_delayed_analysis_cannot_replace_current_scene(self) -> None:
        """A raw frame or a late result must not erase a newer detection."""
        SceneAwarenessTool.record_observation({"objects": ["person"]}, captured_at=95.0)
        SceneAwarenessTool.record_observation({"preview_only": True}, captured_at=99.0)
        SceneAwarenessTool.record_observation({"objects": []}, captured_at=94.0)

        scene = await self._current_scene()
        self.assertEqual(scene.get("entities"), ["person"])
        self.assertTrue(scene.get("person_visible"))
        self.assertEqual(scene.get("age_seconds"), 5.0)

    async def test_recognized_names_come_from_faces_in_the_latest_analyzed_frame(self) -> None:
        """Return only recognized faces and drop them when the next analyzed frame has no match."""
        SceneAwarenessTool.record_observation(
            {"objects": ["person", "chair"], "faces": [{"name": name} for name in (" Avery ", "Unknown", "Avery", "")]},
            captured_at=97.0,
        )
        self.assertEqual((await self._current_scene()).get("recognized_names"), ["Avery"])

        SceneAwarenessTool.record_observation({"preview_only": True}, captured_at=99.0)
        self.assertEqual((await self._current_scene()).get("recognized_names"), ["Avery"])
        SceneAwarenessTool.record_observation({"objects": ["person"], "faces": [{"name": "Unknown"}]}, captured_at=99.0)
        SceneAwarenessTool.record_observation({"faces": [{"name": "Avery"}]}, captured_at=98.0)

        current = await self._current_scene()
        self.assertTrue(current.get("person_visible"))
        self.assertEqual(current.get("recognized_names"), [])

    async def test_visitor_is_offered_once_across_instances(self) -> None:
        """Repeated camera updates and fresh scheduled runs cannot repeat a greeting."""
        SceneAwarenessTool.record_observation({"objects": ["person", "chair"]})
        self.assertTrue(await self._has_arrival())

        self.clock.return_value += 15
        SceneAwarenessTool.record_observation({"objects": ["Alice", "chair"], "faces": [{"name": "Alice"}]})
        self.assertFalse(await self._has_arrival())

    async def test_only_the_claiming_turn_receives_permission_to_greet(self) -> None:
        """Store the one-time claim in the current turn's private state."""
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        claiming_turn = {"request_metadata": {"user_id": "system"}}
        next_turn = {"request_metadata": {"user_id": "system"}}

        await SceneAwarenessTool().async_invoke({"check": "new_visitor"}, claiming_turn)
        await SceneAwarenessTool().async_invoke({"check": "new_visitor"}, next_turn)

        self.assertIs(claiming_turn.get(INITIATIVE_GREETING_ALLOWED), True)
        self.assertNotIn(INITIATIVE_GREETING_ALLOWED, next_turn)

    async def test_only_a_scheduled_turn_can_consume_visitor(self) -> None:
        """A regular user turn cannot claim the greeting opportunity."""
        SceneAwarenessTool.record_observation({"faces": [{"name": "Alice"}]})
        self.assertFalse(await self._has_arrival("operator"))
        self.assertTrue(await self._has_arrival())

    async def test_no_greeting_for_empty_or_stale_camera(self) -> None:
        """A chair and an expired person capture are insufficient."""
        self.assertFalse(await self._has_arrival())
        SceneAwarenessTool.record_observation({"objects": ["chair"]})
        self.assertFalse(await self._has_arrival())
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.clock.return_value += 46
        self.assertFalse(await self._has_arrival())

    async def test_camera_dropout_does_not_create_arrival(self) -> None:
        """One missed frame followed by a person is still continuous occupancy."""
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.assertTrue(await self._has_arrival())

        self.clock.return_value += 120
        SceneAwarenessTool.record_observation({"objects": ["chair"]})
        self.clock.return_value += 15
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.assertFalse(await self._has_arrival())

    async def test_new_visitor_waits_for_greeting_cooldown(self) -> None:
        """Two empty frames reset presence and a new arrival can be greeted after cooldown."""
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.assertTrue(await self._has_arrival())

        for timestamp in (115.0, 130.0):
            self.clock.return_value = timestamp
            SceneAwarenessTool.record_observation({"objects": []})
        self.clock.return_value = 160.0
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.assertFalse(await self._has_arrival())
        self.clock.return_value = 220.0
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.assertTrue(await self._has_arrival())

    async def test_old_arrival_expires_even_if_person_stays_visible(self) -> None:
        """A missed greeting opportunity expires while capture can keep refreshing."""
        SceneAwarenessTool.record_observation({"objects": ["person"]})
        self.clock.return_value += 91
        SceneAwarenessTool.record_observation({"objects": ["person"]})

        self.assertFalse(await self._has_arrival())
