"""Deliver a final public agent answer when a Live turn omitted the presentation tool."""

import asyncio
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from coded_tools.unigo2.agent_events import VOICE_REPLY_PUBLISHED
from coded_tools.unigo2.agent_events import VOICE_REQUEST_ID
from coded_tools.unigo2.agent_events import publish_ui_output


class VoiceReplyMiddleware(AgentMiddleware):
    """Give a correlated direct turn one route to speech even if the model returns plain text."""

    def __init__(self, sly_data: dict[str, Any]) -> None:
        """Keep the same per-turn state used by the robot's presentation tools."""
        super().__init__()
        self._sly_data = sly_data

    async def aafter_agent(self, state: AgentState, runtime: Runtime) -> None:
        """Publish only completed assistant text, excluding trace and tool messages."""
        del runtime
        request_id = self._sly_data.get(VOICE_REQUEST_ID)
        if not isinstance(request_id, str) or not request_id or self._sly_data.get(VOICE_REPLY_PUBLISHED):
            return
        messages = state.get("messages", [])
        if not messages:
            return
        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and not last_message.tool_calls:
            text = last_message.text.strip()
            if text:
                await asyncio.to_thread(publish_ui_output, say=text, request_id=request_id)
