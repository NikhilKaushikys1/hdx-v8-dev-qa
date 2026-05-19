"""
agent/hdx_agent.py
==================
HDX Analytics Agent — multi-provider, single-model implementation.

Supports: anthropic, ollama, openai, openai_compat
Switch provider/model via .env — no code changes needed.

.env examples:
    # Claude (default)
    REACT_PROVIDER=anthropic
    REACT_MODEL=claude-sonnet-4-20250514

    # Ollama local
    REACT_PROVIDER=ollama
    REACT_MODEL=llama3.1:8b
    REACT_BASE_URL=http://127.0.0.1:11434

    # OpenAI
    REACT_PROVIDER=openai
    REACT_MODEL=gpt-4o

    # OpenAI-compatible (vLLM, Groq, LM Studio)
    REACT_PROVIDER=openai_compat
    REACT_MODEL=your-model-name
    REACT_BASE_URL=http://localhost:1234/v1

HOW IT WORKS:
  1. LLM receives user query + full schema context + run_hdx_query tool
  2. LLM decides what SQL to run and calls run_hdx_query
  3. Result is fed back — LLM decides to call again or write final answer
  4. Loop continues until LLM returns no more tool calls

PRESERVED FROM V7:
  - HDX tool (hdx_tool.py) — unchanged
  - Schema cache (schema_cache.py) — unchanged
  - 2-step table selection (compact summary → full schema)
  - Multi-table detection for cross-table queries
  - Session context (last_table, last_sql, last_workflow, time range)
  - SQLite persistence for session state
  - OpenWebUI wrapper (openwebui_wrapper.py) — unchanged
"""

from __future__ import annotations

import os
import re
import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

from agent.hdx_tool import run_hdx_query
from agent.schema_cache import (
    get_schema_for_node1,
    get_table_summary_for_llm,
    get_schema,
)

load_dotenv()

logger = logging.getLogger("hdx.agent")

# ── Config ─────────────────────────────────────────────────────────────────
REACT_PROVIDER       = os.getenv("REACT_PROVIDER",  os.getenv("NODE1_PROVIDER", "anthropic"))
REACT_MODEL          = os.getenv("REACT_MODEL",      os.getenv("NODE1_MODEL",    "claude-sonnet-4-20250514"))
REACT_BASE_URL       = os.getenv("REACT_BASE_URL",   os.getenv("NODE1_BASE_URL", "http://127.0.0.1:11434"))
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "")
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "http://localhost:1234/v1")
OPENAI_COMPAT_API_KEY  = os.getenv("OPENAI_COMPAT_API_KEY", "not-needed")
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "10"))
AGENT_TEMPERATURE    = float(os.getenv("AGENT_TEMPERATURE", "0.0"))
DB_PATH              = os.getenv("HDX_STATE_DB", "hdx_state.db")


# ============================================================
# LLM FACTORY  — same as V7 nodes.py, supports all 4 providers
# ============================================================

def _get_llm():
    """
    Build the LLM client based on REACT_PROVIDER env var.
    Returns a LangChain chat model with tool-calling support.
    """
    t = AGENT_TEMPERATURE
    p = REACT_PROVIDER
    m = REACT_MODEL

    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        print(f"  [LLM] anthropic / {m}")
        return ChatAnthropic(api_key=ANTHROPIC_API_KEY, model=m, temperature=t)

    elif p == "ollama":
        from langchain_ollama import ChatOllama
        print(f"  [LLM] ollama / {m} @ {REACT_BASE_URL}")
        return ChatOllama(base_url=REACT_BASE_URL, model=m, temperature=t)

    elif p == "openai":
        from langchain_openai import ChatOpenAI
        print(f"  [LLM] openai / {m}")
        return ChatOpenAI(api_key=OPENAI_API_KEY, model=m, temperature=t)

    elif p == "openai_compat":
        from langchain_openai import ChatOpenAI
        print(f"  [LLM] openai_compat / {m} @ {REACT_BASE_URL}")
        return ChatOpenAI(
            base_url=OPENAI_COMPAT_BASE_URL,
            api_key=OPENAI_COMPAT_API_KEY,
            model=m,
            temperature=t,
        )

    raise ValueError(
        f"Unknown REACT_PROVIDER='{p}'. "
        f"Valid options: anthropic, ollama, openai, openai_compat"
    )


# ============================================================
# SYSTEM PROMPT
# ============================================================

def _build_system_prompt(
    selected_tables: list,
    schema_contexts: dict,
    session_ctx: str,
    now_str: str,
    is_claude: bool = True,
    time_windows: dict = None,
) -> str:
    # Build schema section with clear per-table boundaries
    schema_section = ""
    for table, schema in schema_contexts.items():
        schema_section += f"\n{'='*60}\n"
        schema_section += f"TABLE: {table} — USE ONLY THESE COLUMNS FOR THIS TABLE\n"
        schema_section += f"{'='*60}\n"
        schema_section += f"{schema}\n"

    tables_list = ", ".join(selected_tables)

    # For non-Claude: build an explicit query plan so LLM knows exactly what to do
    if not is_claude and len(selected_tables) > 1:
        query_plan = "\n## QUERY PLAN — FOLLOW THIS EXACTLY\n"
        query_plan += f"This query requires {len(selected_tables)} separate tool calls:\n"
        for i, table in enumerate(selected_tables, 1):
            query_plan += f"  Step {i}: Query {table} — use ONLY columns listed under TABLE: {table} above\n"
        query_plan += "Execute ALL steps before writing your final answer.\n"
    else:
        query_plan = ""

    # Non-Claude models need more explicit retry instruction
    error_retry_hint = "" if is_claude else (
        "\n- IMPORTANT: After an error your NEXT message MUST be a tool call — "
        "not text. Call run_hdx_query immediately with the corrected SQL.\n"
        "- NEVER use a column from one table in a query for a different table.\n"
        "- Check the TABLE: header above each schema to know which columns belong where."
    )

    # For non-Claude inject pre-computed timestamps; Claude can calculate on its own
    tw = time_windows or {}
    now_ts = tw.get("now", now_str[:19])
    t_5m   = tw.get("t_5m",  "calculate from now-5m")
    t_10m  = tw.get("t_10m", "calculate from now-10m")
    t_15m  = tw.get("t_15m", "calculate from now-15m")
    t_30m  = tw.get("t_30m", "calculate from now-30m")
    t_1h   = tw.get("t_1h",  "calculate from now-1h")
    t_2h   = tw.get("t_2h",  "calculate from now-2h")

    return f"""You are an expert HDX CDN analytics agent.

Current UTC time: {now_str}

{schema_section}
{query_plan}
## YOUR TOOL
You have ONE tool: run_hdx_query
You can query ANY of these tables: {tables_list}
CRITICAL: Each table has its own columns — never use columns from one table in another table's query.

## QUERY EFFICIENCY — IMPORTANT
Be efficient. Use the MINIMUM number of queries needed:
- Simple question (errors, traffic, top hosts) → 1 query with all needed metrics
- Compare two workflows                        → 2 queries max (one per workflow)
- Trend analysis (per-minute breakdown)        → 1 query using toStartOfMinute()
- DO NOT make separate queries for what can be combined in one SQL
- DO NOT make a "raw sample" query unless user explicitly asks for it

## MULTI-TABLE QUERIES
Each table above has a Description that tells you what it is for.
Use those descriptions to decide which table to query — do not guess.
When the user's question spans multiple data sources (e.g. edge delivery + origin ingest):
- Read the Description of each table in the schema above
- Query each relevant table separately using its correct table name and time column
- Use the time column shown in the schema for each table
- NEVER filter by a column like dsSource or workflow to simulate a different table
- NEVER invent a table name — only use tables listed in the schema above

## SQL RULES
- Use EXACT table names from the schemas above
- Always filter by the correct time column for each table
- ALWAYS end every SQL with these two lines:
    SETTINGS hdx_query_max_execution_time=60
    FORMAT JSON
- Never use semicolons
- String columns → use quotes e.g. workflow = 'vod-hes'
- Int columns    → no quotes  e.g. statusCode >= 500
- Use EXACT column names listed under the TABLE header — never mix columns across tables
- For akamai.origin_encoder: fStatusCode and rStatusCode are STRINGS containing HTTP codes
  e.g. '200', '404', '500', '502', '503', '504'
  To filter 5xx: fStatusCode IN ('500','501','502','503','504','505')
  NEVER use >= on string columns — this causes errors
  NEVER use patterns like '5xx' — use exact string values

## TIME RULES — USE THESE EXACT VALUES
Current time: {now_str}
Pre-computed windows (use these directly, do NOT calculate yourself):
- last 5 mins  → start={t_5m}  end={now_ts}
- last 10 mins → start={t_10m} end={now_ts}
- last 15 mins → start={t_15m} end={now_ts}
- last 30 mins → start={t_30m} end={now_ts}
- last 1 hour  → start={t_1h}  end={now_ts}
- last 2 hours → start={t_2h}  end={now_ts}
- No time mentioned → use last 5 mins by default
- Format: toDateTime('YYYY-MM-DD HH:MM:SS')  (no timezone suffix)

## ERROR HANDLING — CRITICAL
- If run_hdx_query returns an error, you MUST call run_hdx_query AGAIN with fixed SQL
- DO NOT write the corrected SQL as text in your response — EXECUTE it via tool call
- DO NOT explain the error and stop — always retry
- Common fixes:
  * Wrong column name → check the TABLE: header above for exact column names for THAT table
  * Type mismatch (String vs Int) → check column type in schema, add/remove quotes
  * Missing SETTINGS/FORMAT JSON → add them
- Keep retrying until you get a successful result or exhaust retries
{error_retry_hint}

## SESSION CONTEXT
{session_ctx}

## RESPONSE FORMAT
After ALL tool calls are complete, write:
1. **Summary** — plain English answer
2. **Data** — markdown tables
3. **Key Observations** — numbered, with 🚨 ⚠️ ✅
4. **Recommendations** — 2-3 actionable next steps
Numbers with commas (32,128 not 32128). Percentages where relevant.
"""


# ============================================================
# TABLE SELECTION  (uses same LLM as agent loop)
# ============================================================

def _select_tables(user_msg: str, last_table: Optional[str]) -> list:
    """
    Ask the LLM to identify ALL tables needed for this query.
    Returns a list — most queries return 1 table, cross-table queries return 2+.
    """
    table_summary = get_table_summary_for_llm()

    context_hint = ""
    if last_table:
        context_hint = (
            f"\nACTIVE SESSION TABLE: {last_table}\n"
            f"For follow-up queries (same time, filter those, break down, now show), "
            f"stay on {last_table} unless the query explicitly needs another table too.\n"
        )

    prompt = (
        f"{context_hint}\n"
        f"## Available tables:\n{table_summary}\n\n"
        f"## User query:\n{user_msg}\n\n"
        f"Which table(s) are needed to answer this query?\n"
        f"- Default to ONE table unless the query EXPLICITLY mentions multiple data sources.\n"
        f"- Only return multiple tables if the user clearly asks to correlate/compare "
        f"data that lives in different tables (e.g. 'check VOD errors AND MSL ingest').\n"
        + ("" if REACT_PROVIDER == "anthropic" else
        f"- Return ONLY table names you are 100% sure are needed. When in doubt pick ONE.\n"
        f"- NEVER include akamai.siem unless user explicitly asks about security/WAF/attacks.\n"
        f"- NEVER include akamai.custom unless user explicitly asks about usage/utilization.\n")
        + f"- When in doubt — return just ONE table.\n"
        f"Reply with ONLY table name(s). No explanation. Example:\n"
        f"akamai.vod"
    )

    system = (
        "You are a database routing assistant for an HDX analytics system. "
        "Given a user query and available tables, identify which table(s) are needed. "
        "Reply with ONLY the table name(s), one per line. No explanation."
    )

    llm      = _get_llm()
    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=prompt),
    ])

    raw    = response.content.strip() if isinstance(response.content, str) else str(response.content).strip()
    schema = get_schema()
    chosen_tables = []

    for line in raw.splitlines():
        line = line.strip().strip(".,;: \n\"'-*")
        if not line:
            continue
        if line in schema:
            chosen_tables.append(line)
        else:
            for key in schema:
                if line.lower() in key.lower() or key.lower().endswith(line.lower()):
                    chosen_tables.append(key)
                    break

    if not chosen_tables:
        fallback = last_table or ("akamai.vod" if "akamai.vod" in schema else list(schema.keys())[0])
        chosen_tables = [fallback]

    # Deduplicate preserving order
    seen = set()
    chosen_tables = [t for t in chosen_tables if not (t in seen or seen.add(t))]

    print(f"  [TableSelect] → {chosen_tables}")
    return chosen_tables


# ============================================================
# SESSION CONTEXT
# ============================================================

def _session_context(session: dict, selected_table: str, table_switched: bool) -> str:
    lines = []
    if session.get("last_workflow"):
        lines.append(f"Last workflow filter: {session['last_workflow']}")
    if session.get("last_time_range"):
        lines.append(
            f"Last time range: {session['last_time_range']} "
            f"({session.get('last_start_time', '')} → {session.get('last_end_time', '')})"
        )
    if not table_switched:
        if session.get("last_filters_desc"):
            lines.append(f"Last filters: {session['last_filters_desc']}")
        if session.get("last_sql"):
            lines.append(f"Last SQL:\n{session['last_sql']}")
    else:
        lines.append(
            f"(Previous query was on a different table — "
            f"use only {selected_table} columns)"
        )
    return "\n".join(lines) if lines else "No previous session context."


# ============================================================
# SQL SAFETY GUARD
# ============================================================

def _ensure_sql_valid(sql: str) -> str:
    sql = sql.rstrip().rstrip(";")
    if "FORMAT JSON" not in sql:
        sql += "\nFORMAT JSON"
    if "SETTINGS" not in sql:
        sql = sql.replace(
            "FORMAT JSON",
            "SETTINGS hdx_query_max_execution_time=60\nFORMAT JSON"
        )
    return sql


# ============================================================
# TOOL EXECUTOR
# ============================================================

def _execute_hdx(sql: str) -> dict:
    sql = _ensure_sql_valid(sql)
    print(f"\n  ── SQL → HDX ──────────────────────────────────────")
    print(sql)
    print(f"  ──────────────────────────────────────────────────\n")
    result = run_hdx_query.invoke({"sql": sql})
    rows   = result.get("result", {}).get("rows", "?") if result.get("status") else "ERROR"
    print(f"  HDX result: rows={rows}, status={result.get('status')}")
    return result


# ============================================================
# SESSION PERSISTENCE  (lightweight SQLite)
# ============================================================

def _db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hdx_sessions (
            thread_id         TEXT PRIMARY KEY,
            last_table        TEXT,
            last_sql          TEXT,
            last_workflow     TEXT,
            last_time_range   TEXT,
            last_start_time   TEXT,
            last_end_time     TEXT,
            last_filters_desc TEXT,
            updated_at        TEXT
        )
    """)
    conn.commit()
    return conn


def _load_session(thread_id: str) -> dict:
    try:
        conn = _db_conn()
        row  = conn.execute(
            "SELECT last_table, last_sql, last_workflow, last_time_range, "
            "last_start_time, last_end_time, last_filters_desc "
            "FROM hdx_sessions WHERE thread_id = ?",
            (thread_id,)
        ).fetchone()
        conn.close()
        if row:
            return {
                "last_table":        row[0],
                "last_sql":          row[1],
                "last_workflow":     row[2],
                "last_time_range":   row[3],
                "last_start_time":   row[4],
                "last_end_time":     row[5],
                "last_filters_desc": row[6],
            }
    except Exception as e:
        logger.warning(f"Session load failed: {e}")
    return {}


def _save_session(thread_id: str, session: dict):
    try:
        conn = _db_conn()
        conn.execute("""
            INSERT INTO hdx_sessions
                (thread_id, last_table, last_sql, last_workflow, last_time_range,
                 last_start_time, last_end_time, last_filters_desc, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(thread_id) DO UPDATE SET
                last_table=excluded.last_table,
                last_sql=excluded.last_sql,
                last_workflow=excluded.last_workflow,
                last_time_range=excluded.last_time_range,
                last_start_time=excluded.last_start_time,
                last_end_time=excluded.last_end_time,
                last_filters_desc=excluded.last_filters_desc,
                updated_at=excluded.updated_at
        """, (
            thread_id,
            session.get("last_table"),
            session.get("last_sql"),
            session.get("last_workflow"),
            session.get("last_time_range"),
            session.get("last_start_time"),
            session.get("last_end_time"),
            session.get("last_filters_desc"),
            datetime.now(timezone.utc).isoformat(),
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Session save failed: {e}")


# ============================================================
# SESSION FIELD EXTRACTORS
# ============================================================

def _extract_workflow(sql: str) -> Optional[str]:
    m = re.search(r"AND workflow = '([^']+)'", sql)
    return m.group(1) if m else None

def _extract_time_range(sql: str):
    matches = re.findall(r"toDateTime\('([^']+)'\)", sql)
    return (matches[0] if matches else None, matches[1] if len(matches) > 1 else None)

def _extract_filters_desc(sql: str) -> str:
    filters = []
    for pattern, label in [
        (r"AND workflow = '([^']+)'",    "workflow={}"),
        (r"AND trafficType = '([^']+)'", "trafficType={}"),
        (r"AND reqHost = '([^']+)'",     "reqHost={}"),
        (r"AND statusCode >= (\d+)",     "statusCode>={}"),
        (r"AND fStatusCode >= (\d+)",    "fStatusCode>={}"),
        (r"AND edgeRegion = (\d+)",      "edgeRegion={}"),
    ]:
        m = re.search(pattern, sql)
        if m:
            filters.append(label.format(m.group(1)))
    return ", ".join(filters) if filters else "none"


# ============================================================
# THINKING BLOCK
# ============================================================

def _thinking_block(
    selected_tables: list,
    sqls: list,
    tool_call_count: int,
    errors: list,
    successful_results: list = None,
) -> str:
    tables_str    = ", ".join(f"`{t}`" for t in selected_tables)
    total_success = len(successful_results) if successful_results else len(sqls)
    total_failed  = tool_call_count - total_success
    count_label   = (
        f"{tool_call_count} "
        f"({total_success} successful"
        f"{f', {total_failed} retried' if total_failed else ''})"
    )

    lines = [
        f"**📊 Tables selected:** {tables_str}",
        f"**🔄 HDX queries made:** {count_label}",
    ]

    # Show ALL SQLs for debugging
    for i, sql in enumerate(sqls, 1):
        lines.append(f"\n**🔍 SQL #{i}:**\n```sql\n{sql}\n```")

    if errors:
        lines.append(f"**⚠️ Errors:** {' | '.join(errors)}")

    return (
        "<details>\n<summary>Thought for a moment</summary>\n\n"
        + "\n".join(lines)
        + "\n\n</details>\n\n"
    )


# ============================================================
# MAIN AGENT CLASS
# ============================================================

class HDXAgent:
    """
    HDX Analytics Agent — multi-provider support via LangChain.
    Switch between Claude, Ollama, OpenAI via REACT_PROVIDER in .env.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        # Validate provider on startup
        self.llm = _get_llm()
        if verbose:
            print(f"  HDXAgent ready | provider={REACT_PROVIDER} model={REACT_MODEL}")

    def run(self, user_request: str, thread_id: str = "default") -> str:
        now_utc = datetime.now(timezone.utc)
        now_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"  HDX AGENT — {now_str}")
            print(f"  Provider: {REACT_PROVIDER} / {REACT_MODEL}")
            print(f"  Thread  : {thread_id}")
            print(f"  Query   : {user_request[:100]}")
            print(f"{'='*60}")

        # ── Load session ──────────────────────────────────────
        session         = _load_session(thread_id)
        last_table      = session.get("last_table")
        selected_tables = _select_tables(user_request, last_table)
        selected_table  = selected_tables[0]
        table_switched  = bool(last_table and last_table != selected_table)

        if self.verbose:
            print(f"  Last table     : {last_table or 'none'}")
            print(f"  Selected tables: {selected_tables}")

        # ── Build system prompt with all needed schemas ────────
        schema_contexts = {t: get_schema_for_node1(t) for t in selected_tables}
        session_ctx     = _session_context(session, selected_table, table_switched)
        is_claude     = (REACT_PROVIDER == "anthropic")

        # Pre-compute time windows — prevents Llama from hallucinating old dates
        from datetime import timedelta
        def _ts(dt): return dt.strftime("%Y-%m-%d %H:%M:%S")
        time_windows = {
            "now":   _ts(now_utc),
            "t_5m":  _ts(now_utc - timedelta(minutes=5)),
            "t_10m": _ts(now_utc - timedelta(minutes=10)),
            "t_15m": _ts(now_utc - timedelta(minutes=15)),
            "t_30m": _ts(now_utc - timedelta(minutes=30)),
            "t_1h":  _ts(now_utc - timedelta(hours=1)),
            "t_2h":  _ts(now_utc - timedelta(hours=2)),
        }

        system_prompt = _build_system_prompt(
            selected_tables, schema_contexts, session_ctx, now_str,
            is_claude=is_claude,
            time_windows=time_windows,
        )

        # ── Bind tool to LLM ──────────────────────────────────
        llm_with_tools = self.llm.bind_tools([run_hdx_query])

        # ── Agentic loop ──────────────────────────────────────
        loop_messages   = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_request),
        ]
        tool_call_count      = 0
        sqls_executed        = []
        errors               = []
        tool_calls_made_results = []  # stores {table, sql, data} for combined analysis

        # Track which tables have been queried — used to nudge non-Claude
        # models that stop early without querying all required tables
        tables_queried  = set()
        tables_required = set(selected_tables)

        print(f"\n  Starting agentic loop (max {AGENT_MAX_ITERATIONS} iters)...")

        for iteration in range(AGENT_MAX_ITERATIONS):
            if self.verbose:
                print(f"\n  [iter {iteration+1}] Calling {REACT_MODEL}...")

            try:
                ai_response = llm_with_tools.invoke(loop_messages)
            except Exception as e:
                print(f"  [Agent] LLM call failed: {e}")
                errors.append(f"LLM error iter {iteration+1}: {e}")
                break

            loop_messages.append(ai_response)

            # Check for tool calls — LangChain unified interface
            tool_calls = getattr(ai_response, "tool_calls", None) or []

            if not tool_calls:
                # LLM returned no tool calls — check if all required tables queried
                missing = tables_required - tables_queried
                if missing and not is_claude:
                    missing_list = ", ".join(missing)
                    print(f"  [nudge] LLM stopped early — missing tables: {missing_list}")

                    # Extract time range from last successful SQL so nudge uses same window
                    last_sql = sqls_executed[-1] if sqls_executed else ""
                    time_matches = re.findall(r"toDateTime\('([^']+)'\)", last_sql)
                    time_hint = ""
                    if len(time_matches) >= 2:
                        time_hint = (
                            f"Use the SAME time range as before: "
                            f"toDateTime('{time_matches[0]}') to toDateTime('{time_matches[1]}')\n"
                        )

                    # Build per-table nudge with SQL template — time already filled in
                    nudge_parts = [
                        f"You still need to query these tables: {missing_list}\n",
                    ]
                    for t in missing:
                        schema_data = get_schema()
                        table_info  = schema_data.get(t, {})
                        time_col    = table_info.get("time_column", "StartTime")
                        cols        = [c["name"] for c in table_info.get("columns", [])][:15]
                        col_preview = ", ".join(cols)

                        # Extract start/end from last successful SQL
                        start_ts = time_matches[0] if len(time_matches) >= 1 else time_windows.get("t_5m", "")
                        end_ts   = time_matches[1] if len(time_matches) >= 2 else time_windows.get("now", "")

                        # Give LLM a ready-to-use SQL template with correct time and table
                        nudge_parts.append(
                            f"\nFor table {t}:\n"
                            f"- Time column: {time_col}\n"
                            f"- Use start: {start_ts}  end: {end_ts}\n"
                            f"- Available columns: {col_preview}\n"
                            f"- Call run_hdx_query with this SQL template (fill in your SELECT columns):\n"
                            f"SELECT <your columns> FROM {t} "
                            f"WHERE {time_col} >= toDateTime('{start_ts}') "
                            f"AND {time_col} <= toDateTime('{end_ts}') "
                            f"SETTINGS hdx_query_max_execution_time=60\nFORMAT JSON\n"
                        )

                    loop_messages.append(HumanMessage(content="".join(nudge_parts)))
                    continue

                print(f"  ✓ Agent finished after {tool_call_count} HDX queries")
                break

            # Execute each tool call
            for tc in tool_calls:
                tool_id = tc.get("id", f"tool_{tool_call_count}")
                sql     = tc.get("args", {}).get("sql", "")

                if self.verbose:
                    print(f"  Tool call: {tc.get('name')} | id={tool_id}")

                result = _execute_hdx(sql)
                tool_call_count += 1
                sqls_executed.append(_ensure_sql_valid(sql))

                # Track which table this query was for
                for t in selected_tables:
                    if t.lower() in sql.lower():
                        tables_queried.add(t)
                        break

                if not result.get("status"):
                    errors.append(f"#{tool_call_count}: {result.get('error','?')[:100]}")
                else:
                    # Store result for combined analysis
                    queried_table = next(
                        (t for t in selected_tables if t.lower() in sql.lower()),
                        "unknown"
                    )
                    tool_calls_made_results.append({
                        "table": queried_table,
                        "sql":   _ensure_sql_valid(sql),
                        "data":  result.get("result", {}).get("data", [])[:20],
                        "rows":  result.get("result", {}).get("rows", 0),
                    })

                # Feed result back as ToolMessage
                loop_messages.append(ToolMessage(
                    content=json.dumps(result),
                    tool_call_id=tool_id,
                ))

        # ── Extract final text ────────────────────────────────
        # For non-Claude: collect ALL results and send to LLM for combined analysis
        # This ensures Llama uses all collected data, not just the last result
        final_text = ""
        last_ai = next(
            (m for m in reversed(loop_messages) if isinstance(m, AIMessage)),
            None
        )
        if last_ai:
            if isinstance(last_ai.content, list):
                final_text = "".join(
                    b.get("text", "") for b in last_ai.content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            else:
                final_text = str(last_ai.content or "")

        # For non-Claude with multiple results — force a combined analysis call
        # Llama tends to only use the last result; this ensures all data is used
        if not is_claude and len(sqls_executed) > 1 and tool_calls_made_results:
            print(f"  [analysis] Forcing combined analysis for {len(tool_calls_made_results)} results...")

            # Build a clear per-result section with column headers from actual data
            result_sections = []
            for i, r in enumerate(tool_calls_made_results):
                rows = r.get("data", [])
                total_rows = r.get("rows", len(rows))
                sql_preview = r["sql"][:400]

                # Format data as markdown table
                if rows:
                    headers = list(rows[0].keys())
                    header_row = " | ".join(headers)
                    separator  = " | ".join(["---"] * len(headers))
                    data_rows  = "\n".join(
                        " | ".join(str(row.get(h, "")) for h in headers)
                        for row in rows[:20]
                    )
                    table_md = f"| {header_row} |\n| {separator} |\n" + "\n".join(
                        f"| {' | '.join(str(row.get(h, '')) for h in headers)} |"
                        for row in rows[:20]
                    )
                else:
                    table_md = "No data returned."

                result_sections.append(
                    f"## Query {i+1}: {r['table']} ({total_rows} rows)\n"
                    f"```sql\n{sql_preview}\n```\n"
                    f"### Results:\n{table_md}\n"
                )

            results_block = "\n\n".join(result_sections)

            analysis_system = """You are an expert CDN analytics engineer analyzing Hydrolix query results.

Your job:
1. Present EACH query result in a clear markdown table
2. Write a combined analysis correlating ALL results together
3. Answer the user's original question directly using the actual numbers

Format your response EXACTLY as:
## Result 1: <table name>
<markdown table of the data>

## Result 2: <table name>  
<markdown table of the data>

## Combined Analysis
**Summary:** <1-2 line direct answer to the question>

**Key Observations:**
1. <observation with actual numbers>
2. <observation with actual numbers>

**Correlation:**
<how the results relate to each other>

**Recommendations:**
1. <actionable recommendation>
2. <actionable recommendation>"""

            analysis_msg = (
                f"Original question: {user_request}\n\n"
                f"Query results:\n\n{results_block}\n\n"
                f"Analyze all results above and answer the original question."
            )

            try:
                analysis_resp = self.llm.invoke([
                    SystemMessage(content=analysis_system),
                    HumanMessage(content=analysis_msg),
                ])
                final_text = analysis_resp.content if isinstance(analysis_resp.content, str) else str(analysis_resp.content)
                print(f"  [analysis] Combined analysis complete ({len(final_text)} chars)")
            except Exception as e:
                print(f"  [analysis] Combined analysis failed: {e} — using loop output")

        if not final_text:
            if errors:
                final_text = "❌ **Query failed**\n\n" + "\n".join(f"- {e}" for e in errors)
            else:
                final_text = "ℹ️ No data found — no traffic matched your filters."

        # ── Build response ────────────────────────────────────
        thinking      = _thinking_block(
            selected_tables, sqls_executed, tool_call_count, errors,
            successful_results=tool_calls_made_results,
        )
        full_response = thinking + final_text

        # ── Persist session ───────────────────────────────────
        last_sql_used  = sqls_executed[-1] if sqls_executed else session.get("last_sql")
        start_t, end_t = _extract_time_range(last_sql_used) if last_sql_used else (None, None)

        _save_session(thread_id, {
            "last_table":        selected_table,
            "last_sql":          last_sql_used[:500] if last_sql_used else None,
            "last_workflow":     _extract_workflow(last_sql_used) if last_sql_used else session.get("last_workflow"),
            "last_time_range":   "agent_determined",
            "last_start_time":   start_t or session.get("last_start_time"),
            "last_end_time":     end_t   or session.get("last_end_time"),
            "last_filters_desc": _extract_filters_desc(last_sql_used) if last_sql_used else "none",
        })

        if self.verbose:
            print(f"\n  ✓ Response: {len(full_response)} chars | {tool_call_count} HDX calls")

        return full_response
