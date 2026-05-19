"""
agent/nodes.py
==============
3-node HDX analytics pipeline.

NODE 1 — sql_generator_node
    2-step LLM approach:
    Step 1 (table selection): LLM sees compact summary of ALL tables+columns+descriptions,
                              picks the right table for the user's query.
    Step 2 (SQL generation):  LLM sees ONLY the chosen table's full schema,
                              generates correct SQL with right column names.

    Prior AI responses are sent only on same-table queries.
    On table switch, old AI responses are omitted — they contain
    column names from a different table which cause hallucination.

NODE 2 — hdx_query_node
    No LLM. Executes SQL from Node 1 against HDX.

NODE 3 — analysis_node
    LLM formats HDX results into readable markdown analysis.
    Prepends a collapsible <details> thinking block showing:
    - Table selected
    - SQL executed
    - HDX result summary
    This renders in OpenWebUI as a collapsible "thought" block.

ROUTER — route_after_sql_gen
"""

from __future__ import annotations

import os
import re
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    ANTHROPIC_API_KEY, OLLAMA_BASE_URL,
    OPENAI_API_KEY, OPENAI_COMPAT_BASE_URL, OPENAI_COMPAT_API_KEY,
    NODE1_PROVIDER, NODE1_MODEL, NODE1_BASE_URL,
    NODE3_PROVIDER, NODE3_MODEL, NODE3_BASE_URL,
    AGENT_TEMPERATURE,
)
from agent.hdx_tool import run_hdx_query
from agent.schema_cache import get_schema_for_node1, get_table_summary_for_llm, get_schema

logger = logging.getLogger("hdx.nodes")
logging.basicConfig(
    level=logging.DEBUG if os.getenv("DEBUG_NODES","false").lower()=="true" else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ============================================================
# PRINT HELPERS
# ============================================================

def _banner(title: str):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")

def _section(title: str, content: str):
    print(f"\n── {title} ──────────────────────────────────────")
    print(content)
    print("─────────────────────────────────────────────────\n")


# ============================================================
# LLM FACTORY
# ============================================================

def _get_llm(provider: str, model: str, base_url: str = None):
    t = AGENT_TEMPERATURE
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(api_key=ANTHROPIC_API_KEY, model=model, temperature=t)
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(base_url=base_url or OLLAMA_BASE_URL, model=model, temperature=t)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(api_key=OPENAI_API_KEY, model=model, temperature=t)
    elif provider == "openai_compat":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(base_url=base_url or OPENAI_COMPAT_BASE_URL,
                          api_key=OPENAI_COMPAT_API_KEY, model=model, temperature=t)
    raise ValueError(f"Unknown provider: {provider}")

def _node1_llm(): return _get_llm(NODE1_PROVIDER, NODE1_MODEL, NODE1_BASE_URL)
def _node3_llm(): return _get_llm(NODE3_PROVIDER, NODE3_MODEL, NODE3_BASE_URL)


# ============================================================
# NODE 1 — STEP 1: LLM TABLE SELECTION
# ============================================================

_TABLE_SELECT_SYSTEM = """You are a database routing assistant for an HDX/Hydrolix CDN analytics system.

Given a user query and a list of available tables with their descriptions and columns,
your ONLY job is to pick the single most appropriate table.

Rules:
- If the user explicitly names a table (e.g. "akamai.vod", "using origin_encoder",
  "use vod table", "from akamai.vod"), ALWAYS pick that exact table — overrides everything.
- Read the Description carefully — it tells you what each table is FOR.
- Read the column names — they confirm what data is available.
- NEVER pick a table with "summary" in the name unless the user explicitly asks
  for summary or aggregated data — summary tables are missing raw columns.
- Respond with ONLY the full table name. Nothing else. Example: akamai.vod
"""


async def _select_table_with_llm(user_msg: str, last_table: Optional[str]) -> str:
    """
    Step 1: Ask the LLM to pick the right table.
    Sends compact summary of ALL tables (names + descriptions + column names).
    Returns the chosen table name.
    """
    table_summary = get_table_summary_for_llm()

    context_hint = ""
    if last_table:
        context_hint = f"""
ACTIVE SESSION TABLE: {last_table}
The user is in an active session currently querying {last_table}.
ONLY switch to a different table if the user EXPLICITLY names another table.
The following phrases mean STAY on {last_table} — do NOT switch:
  "same timeframe", "same time", "now show", "also check", "what about",
  "filter those", "break it down", "split by", "show me", "can you get",
  "for the same", "in that period", "those results", "drill down"
When in doubt — STAY on {last_table}.
"""

    user_prompt = f"""{context_hint}
## Available tables:
{table_summary}

## User query:
{user_msg}

Which table should be used? Reply with ONLY the table name."""

    print(f"  [Node1/Step1] Asking LLM to select table...")
    _section("TABLE SELECTION PROMPT", f"[SYSTEM]\n{_TABLE_SELECT_SYSTEM}\n\n[USER]\n{user_prompt[:800]}")

    try:
        llm      = _node1_llm()
        response = await llm.ainvoke([
            SystemMessage(content=_TABLE_SELECT_SYSTEM),
            HumanMessage(content=user_prompt),
        ])
        chosen = response.content.strip() if isinstance(response.content, str) else str(response.content).strip()
        chosen = chosen.strip(".,;: \n\"'")

        schema = get_schema()
        if chosen in schema:
            print(f"  [Node1/Step1] LLM chose table: {chosen}")
            return chosen
        else:
            # Partial match — e.g. LLM returned "origin_encoder" not "akamai.origin_encoder"
            for key in schema.keys():
                if chosen.lower() in key.lower() or key.lower().endswith(chosen.lower()):
                    print(f"  [Node1/Step1] LLM chose '{chosen}' → matched to '{key}'")
                    return key
            print(f"  [Node1/Step1] LLM returned unknown table '{chosen}' — falling back")
            return last_table or ("akamai.vod" if "akamai.vod" in schema else list(schema.keys())[0])
    except Exception as e:
        print(f"  [Node1/Step1] Table selection failed: {e} — using last_table or default")
        schema = get_schema()
        return last_table or ("akamai.vod" if "akamai.vod" in schema else list(schema.keys())[0])


# ============================================================
# NODE 1 — SESSION CONTEXT
# ============================================================

def _session_context(state: dict, selected_table: str, table_switched: bool) -> str:
    """
    Compact session summary for Node 1 SQL generation step.

    Same table  -> pass last_sql, last_filters, time range
    Table switch -> omit last_sql and last_filters (wrong column names)
                    only pass time range (reusable across tables)
    """
    lines = []

    if state.get("last_workflow"):
        lines.append(f"Last workflow filter used: {state['last_workflow']}")

    if state.get("last_time_range"):
        lines.append(
            f"Last time range: {state['last_time_range']} "
            f"({state.get('last_start_time', '')} -> {state.get('last_end_time', '')})"
        )

    if not table_switched:
        if state.get("last_filters_desc"):
            lines.append(f"Last filters applied: {state['last_filters_desc']}")
        if state.get("last_sql"):
            lines.append(f"Last SQL used:\n{state['last_sql']}")
    else:
        lines.append(
            f"(Previous query was on a different table — "
            f"use only {selected_table} columns from the schema above)"
        )

    return "\n".join(lines) if lines else "No previous session context."


# ============================================================
# NODE 1 — STEP 2: SQL GENERATION SYSTEM PROMPT
# ============================================================

_SQL_GEN_SYSTEM = """{schema_context}

## YOUR ROLE:
You are an HDX SQL generator. Write a correct SQL query for the table and
columns shown above. The schema above is your ONLY source of valid column names.

Output a JSON object with exactly these fields:
{{
  "sql": "<complete SQL query>",
  "time_range": "<label like last_5_minutes, last_1_hour, custom_range>",
  "reasoning": "<one line: what you understood and what SQL you wrote>",
  "needs_context": <true if referencing prior results>,
  "skip_hdx": <true only if purely conversational — no data needed>
}}

## CONTEXT RULES:
- If user says "filter those", "same workflow", "same period", "now show by region" ->
  set needs_context=true and USE the prior SQL/filters from session context
- If user says "same time" -> reuse the same toDateTime values from last SQL
- If user adds a new filter -> build new SQL incorporating prior filters + new one

## TIME RULES:
- Current UTC time: {now_str}
- "last 5 mins"  -> start = now-5m, end = now
- "last 1 hour"  -> start = now-1h, end = now
- "last 2 hours" -> start = now-2h, end = now
- No time mentioned -> default last 5 minutes
- Format: toDateTime('YYYY-MM-DD HH:MM:SS')  (NO timezone suffix)

## Session context:
{session_ctx}

## OUTPUT: Valid JSON only. No markdown. No explanation outside the JSON.
"""


# ============================================================
# NODE 1 — MAIN FUNCTION
# ============================================================

async def sql_generator_node(state: dict) -> dict:
    """
    NODE 1 — SQL Generator (2-step)

    Step 1: LLM picks the right table from a compact all-tables summary with descriptions.
    Step 2: LLM generates SQL using ONLY the chosen table's full schema.
    """
    _banner("NODE 1 — SQL Generator")
    print(f"  Provider: {NODE1_PROVIDER} / {NODE1_MODEL}")

    messages = state.get("messages", [])
    user_msg = state.get("user_request", "") or next(
        (m.content for m in reversed(messages) if isinstance(m, HumanMessage)), ""
    )

    now_utc = datetime.now(timezone.utc)
    now_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

    all_msgs   = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    prior_msgs = all_msgs[:-1]

    print(f"\n  [Node1] Messages in state : {len(messages)}")
    print(f"  [Node1] Prior turns       : {len(prior_msgs)}")
    if prior_msgs:
        for i, m in enumerate(prior_msgs):
            mtype   = "USER" if isinstance(m, HumanMessage) else "AGENT"
            preview = (m.content if isinstance(m.content, str) else str(m.content))[:100]
            print(f"  [Node1]   [{i+1}] {mtype}: {preview}...")
    else:
        print("  [Node1]   (Turn 1 — no prior messages)")

    # ── STEP 1: LLM picks the table ──────────────────────────
    last_table     = state.get("last_table")
    selected_table = await _select_table_with_llm(user_msg, last_table)
    table_switched = bool(last_table and last_table != selected_table)

    print(f"  [Node1] Last table     : {last_table or 'none'}")
    print(f"  [Node1] Selected table : {selected_table}")
    if table_switched:
        print(f"  [Node1] TABLE SWITCH — old AI responses and SQL omitted from context")

    # ── STEP 2: Build session context + schema, generate SQL ─
    session_ctx    = _session_context(state, selected_table, table_switched)
    schema_context = get_schema_for_node1(selected_table)

    system_prompt = _SQL_GEN_SYSTEM.format(
        schema_context=schema_context,
        now_str=now_str,
        session_ctx=session_ctx,
    )

    llm_messages = [SystemMessage(content=system_prompt)]

    for m in prior_msgs:
        if isinstance(m, HumanMessage):
            llm_messages.append(HumanMessage(
                content=f"[PRIOR USER QUERY]\n{m.content}"
            ))
        elif isinstance(m, AIMessage):
            if table_switched:
                llm_messages.append(AIMessage(
                    content="[PRIOR RESPONSE OMITTED — was for a different table]"
                ))
            else:
                ai_content = m.content if isinstance(m.content, str) else str(m.content)
                llm_messages.append(AIMessage(
                    content=f"[PRIOR AGENT RESPONSE — context only]\n{ai_content[:1500]}"
                ))

    llm_messages.append(HumanMessage(
        content=f"[CURRENT QUERY]\n{user_msg}\n\nOutput JSON only."
    ))

    print("\n" + "█"*60)
    print(f"  FULL PROMPT TO NODE 1 LLM — STEP 2 ({len(llm_messages)} messages)")
    print("█"*60)
    for i, m in enumerate(llm_messages):
        mtype     = type(m).__name__
        content_s = m.content if isinstance(m.content, str) else str(m.content)
        print(f"\n  [{i+1}] {mtype}:")
        print(f"  {content_s[:600]}{'...' if len(content_s) > 600 else ''}")
    print("\n" + "█"*60 + "\n")

    print(f"  [Node1/Step2] Generating SQL with {NODE1_MODEL}...")

    try:
        llm      = _node1_llm()
        response = await llm.ainvoke(llm_messages)
        raw      = response.content if isinstance(response.content, str) else str(response.content)
        raw      = re.sub(r"```json\s*|\s*```", "", raw).strip()

        _section("RESPONSE <- NODE 1 LLM", raw)

        parsed        = json.loads(raw)
        sql           = parsed.get("sql", "").strip()
        reasoning     = parsed.get("reasoning", "")
        needs_context = parsed.get("needs_context", False)
        skip_hdx      = parsed.get("skip_hdx", False)
        time_range    = parsed.get("time_range", "custom_range")

        if sql and "FORMAT JSON" not in sql:
            sql += "\nFORMAT JSON"
        if sql and "SETTINGS" not in sql:
            sql = sql.replace("FORMAT JSON",
                              "SETTINGS hdx_query_max_execution_time=60\nFORMAT JSON")

        print(f"  ✓ Reasoning    : {reasoning}")
        print(f"  ✓ Time range   : {time_range}")
        print(f"  ✓ Table        : {selected_table}")
        print(f"  ✓ needs_context: {needs_context}  skip_hdx: {skip_hdx}")
        print(f"  ✓ SQL preview  :\n{sql[:300]}...")

        return {
            "generated_sql":  sql,
            "sql_reasoning":  reasoning,
            "needs_context":  needs_context,
            "skip_hdx":       skip_hdx,
            "time_range":     time_range,
            "current_step":   "sql_generated",
            "last_table":     selected_table,
            "hdx_error":      None,
        }

    except json.JSONDecodeError as e:
        print(f"  ✗ JSON parse failed: {e} — trying SQL extraction")
        sql = _extract_sql_fallback(raw, now_utc, user_msg, state, selected_table)
        if sql:
            return {
                "generated_sql":  sql,
                "sql_reasoning":  f"Fallback SQL extraction (JSON parse failed: {e})",
                "needs_context":  False,
                "skip_hdx":       False,
                "time_range":     "last_5_minutes",
                "current_step":   "sql_generated_fallback",
                "last_table":     selected_table,
                "hdx_error":      None,
                "errors":         state.get("errors", []) + [f"Node1 JSON parse failed: {e}"],
            }
        return _sql_gen_error(state, str(e), selected_table)

    except Exception as e:
        print(f"  ✗ LLM call failed: {e}")
        return _sql_gen_error(state, str(e), selected_table)


def _extract_sql_fallback(raw: str, now_utc: datetime, user_msg: str,
                           state: dict, selected_table: str = None) -> str:
    sql_match = re.search(r"SELECT[\s\S]+?FORMAT JSON", raw, re.IGNORECASE)
    if sql_match:
        print("  ✓ Extracted raw SQL from response")
        return sql_match.group(0).strip()

    end     = now_utc
    start   = now_utc - timedelta(minutes=5)
    start_s = start.strftime("%Y-%m-%d %H:%M:%S")
    end_s   = end.strftime("%Y-%m-%d %H:%M:%S")

    table    = selected_table or state.get("last_table", "akamai.vod")
    workflow = ""
    m = re.search(r'\b(vod-hes|apix|live|vod)\b', user_msg.lower())
    if m:
        workflow = f"AND workflow = '{m.group(1)}'"

    if "origin_encoder" in table or "origin_other" in table:
        time_col = "StartTime"
        column   = "fFwdHostname"
    elif "siem" in table:
        time_col = "timestamp"
        column   = "clientIP"
    else:
        time_col = "reqTimeSec"
        column   = "reqHost"

    sql = f"""SELECT {column}, count() AS request_count
FROM {table}
WHERE {time_col} >= toDateTime('{start_s}')
AND {time_col} <= toDateTime('{end_s}')
{workflow}
GROUP BY {column}
ORDER BY request_count DESC
LIMIT 10
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON"""

    print("  ✓ Built minimal fallback SQL via regex")
    return sql


def _sql_gen_error(state: dict, error: str, selected_table: str = None) -> dict:
    return {
        "generated_sql":  None,
        "sql_reasoning":  f"SQL generation failed: {error}",
        "needs_context":  False,
        "skip_hdx":       True,
        "time_range":     "",
        "current_step":   "sql_gen_error",
        "last_table":     selected_table or state.get("last_table"),
        "hdx_error":      f"SQL generation failed: {error}",
        "errors":         state.get("errors", []) + [f"Node1 failed: {error}"],
    }


# ============================================================
# NODE 2 — hdx_query_node
# ============================================================

async def hdx_query_node(state: dict) -> dict:
    """
    NODE 2 — HDX Query Execution
    No LLM. Executes SQL from Node 1 against HDX.
    last_table already set by Node 1 — not overwritten here.
    """
    _banner("NODE 2 — HDX Query Execution (tool call)")

    sql = state.get("generated_sql", "").strip()

    if not sql:
        print("  ✗ No SQL from Node 1 — skipping")
        return {
            "hdx_raw_results":   None,
            "hdx_query_summary": "No SQL generated.",
            "hdx_error":         "No SQL from Node 1.",
            "current_step":      "hdx_skipped",
        }

    _section("SQL → HDX", sql)
    print("  → Calling run_hdx_query tool...")

    import asyncio
    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: run_hdx_query.invoke({"sql": sql}))

    result_str = json.dumps(result, indent=2)
    _section("RESPONSE <- HDX", result_str[:4000] + ("..." if len(result_str) > 4000 else ""))

    if not result.get("status"):
        error_msg = result.get("error", "Unknown HDX error")
        print(f"  ✗ HDX error: {error_msg}")
        return {
            "hdx_raw_results":   None,
            "hdx_sql_executed":  sql,
            "hdx_query_summary": f"Failed: {error_msg[:100]}",
            "hdx_error":         error_msg,
            "current_step":      "hdx_error",
            "errors":            state.get("errors", []) + [f"HDX error: {error_msg}"],
            "retry_count":       state.get("retry_count", 0) + 1,
        }

    raw_result = result.get("result", {})
    rows       = raw_result.get("rows", 0) if isinstance(raw_result, dict) else 0
    print(f"  ✓ HDX query complete — {rows} rows returned")

    filters_desc         = _extract_filters_desc(sql)
    workflow             = _extract_workflow(sql)
    start_date, end_date = _extract_time_range(sql)

    return {
        "hdx_raw_results":   {"status": True, "result": raw_result, "sql": sql},
        "hdx_sql_executed":  sql,
        "hdx_query_summary": f"Rows: {rows} | SQL executed successfully",
        "hdx_error":         None,
        "current_step":      "hdx_complete",
        "last_sql":          sql[:500],
        "last_workflow":     workflow or state.get("last_workflow"),
        "last_time_range":   state.get("time_range", state.get("last_time_range")),
        "last_start_time":   start_date or state.get("last_start_time"),
        "last_end_time":     end_date   or state.get("last_end_time"),
        "last_filters_desc": filters_desc,
        # last_table NOT set here — already set correctly by Node 1
    }


def _extract_filters_desc(sql: str) -> str:
    filters = []
    m = re.search(r"AND workflow = '([^']+)'", sql)
    if m: filters.append(f"workflow={m.group(1)}")
    m = re.search(r"AND trafficType = '([^']+)'", sql)
    if m: filters.append(f"trafficType={m.group(1)}")
    m = re.search(r"AND reqHost = '([^']+)'", sql)
    if m: filters.append(f"reqHost={m.group(1)}")
    m = re.search(r"AND statusCode >= (\d+)", sql)
    if m: filters.append(f"statusCode>={m.group(1)}")
    m = re.search(r"AND fStatusCode >= (\d+)", sql)
    if m: filters.append(f"fStatusCode>={m.group(1)}")
    m = re.search(r"AND edgeRegion = (\d+)", sql)
    if m: filters.append(f"edgeRegion={m.group(1)}")
    return ", ".join(filters) if filters else "none"


def _extract_workflow(sql: str) -> Optional[str]:
    m = re.search(r"AND workflow = '([^']+)'", sql)
    return m.group(1) if m else None


def _extract_time_range(sql: str) -> tuple[Optional[str], Optional[str]]:
    start = end = None
    matches = re.findall(r"toDateTime\('([^']+)'\)", sql)
    if len(matches) >= 1: start = matches[0]
    if len(matches) >= 2: end   = matches[1]
    return start, end


# ============================================================
# NODE 3 — analysis_node
# ============================================================

_NODE3_SYSTEM = """You are an expert CDN traffic analytics engineer.
You receive raw HDX (Hydrolix) query results and produce clear, insightful analysis.

## Format:
- 1-2 line executive summary first
- Markdown table for any ranking/grouped data
- Numbers with commas: 32,128 not 32128
- Percentages where relevant

## Structure:
1. **Summary** — plain English answer to what was asked
2. **Data** — markdown table of results
3. **Key Observations** — numbered insights
4. **Recommendations** — 2-3 actionable next steps

Be concise. Every sentence must add value."""


def _format_results(raw_results: Dict[str, Any], max_rows: int = 50) -> str:
    if not raw_results:
        return "No data returned."

    result = raw_results.get("result", {})
    sql    = raw_results.get("sql", "")
    lines  = [f"SQL executed:\n{sql}\n"]

    if isinstance(result, dict):
        if "data" in result:
            rows = result["data"][:max_rows]
            lines.append(f"Rows returned: {result.get('rows', len(rows))}")
            lines.append(json.dumps(rows, indent=2))
            extra = result.get("rows", 0) - max_rows
            if extra > 0:
                lines.append(f"... ({extra} more rows)")
        elif "error" in result:
            lines.append(f"ERROR: {result['error']}")
        else:
            lines.append(json.dumps(result, indent=2)[:3000])

    return "\n".join(lines)


def _build_thinking_block(state: dict, sql_executed: str, hdx_error: str) -> str:
    """
    Build the collapsible <details> thinking block shown in OpenWebUI.
    Displays table selection, SQL, and HDX result summary.
    Enable in OpenWebUI: Settings → Interface → Render HTML → ON
    """
    selected_table = state.get("last_table", "unknown")
    reasoning      = state.get("sql_reasoning", "")
    hdx_summary    = state.get("hdx_query_summary", "")
    errors         = state.get("errors", [])

    lines = []
    lines.append(f"**📊 Table selected:** `{selected_table}`")

    if reasoning:
        lines.append(f"**💭 Reasoning:** {reasoning}")

    if sql_executed:
        lines.append("")
        lines.append("**🔍 SQL executed:**")
        lines.append(f"```sql\n{sql_executed}\n```")

    if hdx_summary:
        lines.append(f"**📥 HDX result:** {hdx_summary}")

    if hdx_error:
        lines.append(f"**❌ HDX error:** {hdx_error}")

    if errors:
        lines.append(f"**⚠️ Pipeline errors:** {' | '.join(errors)}")

    thinking_md = "\n".join(lines)

    return f"""<details>
<summary>Thought for a moment</summary>

{thinking_md}

</details>

"""


async def analysis_node(state: dict) -> dict:
    _banner("NODE 3 — Analysis")
    print(f"  Provider: {NODE3_PROVIDER} / {NODE3_MODEL}")

    hdx_results   = state.get("hdx_raw_results")
    hdx_error     = state.get("hdx_error")
    reasoning     = state.get("sql_reasoning", "")
    query_summary = state.get("hdx_query_summary", "")
    time_range    = state.get("time_range", "")
    messages      = state.get("messages", [])
    sql_executed  = state.get("hdx_sql_executed") or state.get("generated_sql", "")

    # ── Build thinking block (always, even on error) ──────────
    thinking_block = _build_thinking_block(state, sql_executed, hdx_error or "")

    # ── Error path ────────────────────────────────────────────
    if hdx_error and not hdx_results:
        response = thinking_block + (
            f"❌ **Query failed**\n\n"
            f"**Reason:** {hdx_error}\n\n"
            f"**What I tried:** {reasoning}\n\n"
            "Try rephrasing or check your filter values."
        )
        return {
            "final_response":    response,
            "analysis_complete": True,
            "current_step":      "done",
            "messages":          [AIMessage(content=response)],
        }

    # ── No data path ──────────────────────────────────────────
    if not hdx_results:
        response = thinking_block + (
            f"ℹ️ **No data found**\n\n"
            f"**What I understood:** {reasoning}\n\n"
            "No results returned — no traffic matched your filters in this time window."
        )
        return {
            "final_response":    response,
            "analysis_complete": True,
            "current_step":      "done",
            "messages":          [AIMessage(content=response)],
        }

    # ── Success path — call Node 3 LLM ───────────────────────
    context_lines = []
    for msg in messages[-20:]:
        if isinstance(msg, HumanMessage):
            context_lines.append(f"Prior query: {msg.content[:150]}")
        elif isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            context_lines.append(f"Prior response: {content[:200]}...")

    data_str    = _format_results(hdx_results)
    user_prompt = f"""## Session context
{chr(10).join(context_lines) if context_lines else 'First query in session.'}

## What was asked
{reasoning}

## Query info
{query_summary} | {time_range}

## HDX results
{data_str}

Produce complete analysis."""

    _section("PROMPT → NODE 3 LLM",
             f"[SYSTEM]\n{_NODE3_SYSTEM}\n\n[USER]\n{user_prompt}")

    print(f"  → Calling {NODE3_MODEL}...")

    llm      = _node3_llm()
    response = await llm.ainvoke([
        SystemMessage(content=_NODE3_SYSTEM),
        HumanMessage(content=user_prompt),
    ])

    if isinstance(response.content, list):
        final_text = "".join(
            b.get("text","") for b in response.content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    else:
        final_text = response.content

    print(f"  ✓ Analysis complete ({len(final_text)} chars)")

    # Prepend thinking block to the analysis
    full_response = thinking_block + final_text

    return {
        "final_response":    full_response,
        "analysis_complete": True,
        "current_step":      "done",
        "messages":          [AIMessage(content=full_response)],
    }


# ============================================================
# ROUTER
# ============================================================

def route_after_sql_gen(state: dict) -> Literal["hdx_query_node", "analysis_node"]:
    if state.get("skip_hdx"):
        print("  [Router] skip_hdx=True → analysis_node")
        return "analysis_node"
    sql = state.get("generated_sql", "").strip()
    if sql:
        print("  [Router] SQL ready → hdx_query_node")
        return "hdx_query_node"
    print("  [Router] No SQL → analysis_node")
    return "analysis_node"
