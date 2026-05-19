"""
agent/graph.py
==============
Public API wrapper for the HDX Analytics Agent.

ARCHITECTURE CHANGE from V7:
  Old: LangGraph StateGraph with 3 nodes + SQLite checkpointer
  New: Native Anthropic SDK agentic loop (HDXAgent) + lightweight SQLite session

SAME PUBLIC API — openwebui_wrapper.py and main.py are UNCHANGED:
  await run_agent(user_message, thread_id)
  async for token in stream_agent(user_message, thread_id)
  get_graph_diagram()
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncGenerator

from agent.hdx_agent import HDXAgent
from agent.schema_cache import get_schema

logger = logging.getLogger("hdx.graph")

# One agent instance reused across all requests (thread-safe — stateless per run)
_agent: HDXAgent | None = None


def _get_agent() -> HDXAgent:
    global _agent
    if _agent is None:
        _agent = HDXAgent(verbose=True)
    return _agent


# ============================================================
# PUBLIC API  (identical signatures to V7 graph.py)
# ============================================================

async def run_agent(user_message: str, thread_id: str = "default") -> str:
    """
    Run the HDX agent for a single turn.
    Returns the final response string.
    Session state persisted to SQLite via HDXAgent internally.
    """
    get_schema()  # warm schema cache — no-op if already loaded
    agent = _get_agent()

    # HDXAgent.run() is sync — run in executor to not block the event loop
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None, lambda: agent.run(user_message, thread_id=thread_id)
    )
    return response


async def stream_agent(
    user_message: str,
    thread_id: str = "default",
) -> AsyncGenerator[str, None]:
    """
    Stream the agent response.
    Runs the full agent, then yields the response in chunks.
    openwebui_wrapper.py uses this for SSE streaming.
    """
    response = await run_agent(user_message, thread_id=thread_id)

    # Yield in small chunks for a natural streaming feel in OpenWebUI
    chunk_size = 8
    for i in range(0, len(response), chunk_size):
        yield response[i:i + chunk_size]
        await asyncio.sleep(0)


def get_graph_diagram() -> str:
    return (
        "HDX ReAct Agent (Native Anthropic SDK)\n"
        "START → [Table Selection] → [Agentic Loop] → END\n"
        "         Claude decides tool calls (0-N run_hdx_query calls)"
    )
