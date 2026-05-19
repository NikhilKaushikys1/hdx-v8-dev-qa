"""
agent/state.py
==============
AgentState for the HDX v6 pipeline.

Persistence model:
  - SQLite via AsyncSqliteSaver stores one checkpoint per thread_id
  - Heavy fields (hdx_raw_results, hdx_sql_executed) are ephemeral —
    reset every run, never grow the DB
  - All last_* fields are lightweight strings — persisted, survive restarts
  - messages trimmed to last MAX_MESSAGE_PAIRS pairs in graph.py

Field ownership:
  graph.py    → messages (trimmed), user_request, iteration_count
  Node 1      → generated_sql, sql_reasoning, needs_context, skip_hdx,
                 time_range, last_table
  Node 2      → hdx_raw_results, hdx_sql_executed, hdx_query_summary,
                 hdx_error, last_sql, last_workflow, last_time_range,
                 last_start_time, last_end_time, last_filters_desc
  Node 3      → final_response, analysis_complete, messages (appends AIMessage)
"""

from __future__ import annotations

from typing import Annotated, Optional, Any, Dict, List
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):

    # ── Conversation history ──────────────────────────────────
    # add_messages reducer APPENDS new messages to existing list.
    # graph.py trims to last MAX_MESSAGE_PAIRS pairs before each run.
    messages: Annotated[List[BaseMessage], add_messages]

    # ── Current request ───────────────────────────────────────
    user_request:    str
    iteration_count: int

    # ── Node 1 — SQL generation ───────────────────────────────
    generated_sql:  Optional[str]   # Complete SQL string from LLM
    sql_reasoning:  str             # One-line explanation of what was generated
    needs_context:  bool            # True if query builds on prior results
    skip_hdx:       bool            # True if no HDX query needed (conversational)
    time_range:     str             # Label: last_5_minutes, last_1_hour, etc.

    # ── Node 2 — HDX execution ────────────────────────────────
    hdx_raw_results:   Optional[Dict[str, Any]]  # NOT persisted — reset each run
    hdx_sql_executed:  Optional[str]             # NOT persisted — reset each run
    hdx_query_summary: str
    hdx_error:         Optional[str]

    # ── Node 3 — Analysis ─────────────────────────────────────
    final_response:    str
    analysis_complete: bool

    # ── Control / error handling ──────────────────────────────
    current_step: str
    errors:       List[str]
    retry_count:  int

    # ── Session context — PERSISTED in SQLite ─────────────────
    # Lightweight strings that survive restarts.
    # Give Node 1 follow-up context: "same workflow", "same time", etc.
    # Field names must exactly match what nodes.py reads/writes.
    last_table:        Optional[str]  # e.g. "akamai.origin_encoder"
    last_sql:          Optional[str]  # Last SQL executed (first 500 chars)
    last_workflow:     Optional[str]  # e.g. "vod-hes"
    last_time_range:   Optional[str]  # e.g. "last_5_minutes"
    last_start_time:   Optional[str]  # e.g. "2026-03-01 05:00:00"
    last_end_time:     Optional[str]  # e.g. "2026-03-01 05:05:00"
    last_filters_desc: Optional[str]  # e.g. "workflow=vod-hes, statusCode>=500"
