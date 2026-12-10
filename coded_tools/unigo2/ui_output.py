"""Agent-owned presentation tool for the robot's browser and speaker."""

from __future__ import annotations

import asyncio
from typing import Any
from typing import Dict

from neuro_san.interfaces.coded_tool import CodedTool

from coded_tools.unigo2.agent_events import VOICE_REPLY_PUBLISHED
from coded_tools.unigo2.agent_events import VOICE_REQUEST_ID
from coded_tools.unigo2.agent_events import publish_ui_output
from coded_tools.unigo2.scene_awareness_tool import INITIATIVE_GREETING_ALLOWED
from coded_tools.unigo2.scene_awareness_tool import SceneAwarenessTool


class UiOutputTool(CodedTool):
    """Publish only explicit agent thoughts and speech to the presentation layer."""

    async def async_invoke(self, args: Dict[str, Any], sly_data: Dict[str, Any]) -> Any:
        """Deliver validated presentation text and preserve the caller's request ID."""
        thought = args.get("thought", "")
        say = args.get("say", "")
        heard = args.get("heard", "")
        if (
            not isinstance(thought, str)
            or not isinstance(say, str)
            or not isinstance(heard, str)
        ):
            return "thought, say, and heard must be strings. End this event turn now."
        if not thought.strip() and not say.strip():
            return (
                "Silence selected. End this event turn now without calling "
                "ui_output or any other tool again."
            )

        request_id = sly_data.get(VOICE_REQUEST_ID)
        initiative = SceneAwarenessTool.is_scheduled_turn(sly_data)
        if initiative and say.strip() and not sly_data.pop(INITIATIVE_GREETING_ALLOWED, False):
            return "No new visitor is available for a greeting. End this event turn now."
        routing: dict[str, str] = {}
        if request_id:
            routing["request_id"] = request_id
        elif initiative:
            routing["source"] = "initiative"
        delivered = await asyncio.to_thread(
            publish_ui_output,
            thought=thought,
            say=say,
            heard=heard,
            **routing,
        )
        if delivered:
            if request_id and say.strip():
                sly_data.update({VOICE_REPLY_PUBLISHED: True})
            return "Output delivered. End this event turn now; do not call ui_output again."
        return (
            "The presentation adapter is unavailable. End this event turn now; "
            "do not retry ui_output."
        )
