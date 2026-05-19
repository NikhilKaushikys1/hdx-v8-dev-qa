"""
agent/schema_cache.py
=====================
HDX schema discovery and local caching.

On first call (or if cache is missing/stale):
  - Fetches all tables from system.tables
  - Fetches all columns from system.columns (one query)
  - Saves to hdx_schema_cache.json

On subsequent calls:
  - Loads from local JSON — no HDX call needed

Table selection is done by the LLM (2-step in nodes.py).
get_schema_for_node1() takes an already-chosen table name
and returns the full schema for ONLY that table.
get_table_summary_for_llm() returns a compact all-tables summary
with descriptions, used by the LLM in step 1 to pick the right table.
"""

from __future__ import annotations

import os
import json
import logging
import requests
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("hdx.schema_cache")

HDX_URL           = os.getenv("HDX_URL",   "https://viacom18.trafficpeak.live/query")
HDX_TOKEN         = os.getenv("HDX_TOKEN", "")
HDX_ADMIN_COMMENT = os.getenv("HDX_ADMIN_COMMENT", "")
CACHE_TTL_HOURS   = int(os.getenv("HDX_SCHEMA_CACHE_TTL_HOURS", "24"))
CACHE_FILE        = os.getenv("HDX_SCHEMA_CACHE_FILE", "hdx_schema_cache.json")

SKIP_DATABASES = {"system", "information_schema", "INFORMATION_SCHEMA", "hydro"}
SKIP_TABLES    = {"summary", "summary2", "summaryNew", "summary_cmcd"}


# ============================================================
# HDX QUERY HELPER
# ============================================================

def _run_sql(sql: str) -> Optional[List[Dict]]:
    if not HDX_TOKEN:
        logger.error("HDX_TOKEN not set — cannot fetch schema")
        return None

    if HDX_ADMIN_COMMENT and "hdx_query_admin_comment" not in sql:
        sql = sql.replace(
            "SETTINGS hdx_query_max_execution_time=60",
            f"SETTINGS hdx_query_max_execution_time=60,\n"
            f"  hdx_query_admin_comment='{HDX_ADMIN_COMMENT}'"
        )

    headers = {
        "Authorization": f"Bearer {HDX_TOKEN}",
        "Content-Type":  "application/json",
        "Accept":        "application/json",
    }

    try:
        resp = requests.post(HDX_URL, headers=headers, data=sql, timeout=30)
        if resp.status_code == 200:
            return resp.json().get("data", [])
        else:
            logger.error(f"Schema fetch failed HTTP {resp.status_code}: {resp.text[:200]}")
            return None
    except Exception as e:
        logger.error(f"Schema fetch exception: {e}")
        return None


# ============================================================
# FETCH FROM HDX
# ============================================================

def _fetch_tables() -> List[Dict]:
    skip_list = ", ".join(f"'{d}'" for d in SKIP_DATABASES)
    sql = f"""SELECT database, name AS table_name, engine
FROM system.tables
WHERE database NOT IN ({skip_list})
ORDER BY database, name
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON"""
    return _run_sql(sql) or []


def _fetch_all_columns() -> List[Dict]:
    skip_list = ", ".join(f"'{d}'" for d in SKIP_DATABASES)
    sql = f"""SELECT database, table, name, type
FROM system.columns
WHERE database NOT IN ({skip_list})
ORDER BY database, table, position
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON"""
    return _run_sql(sql) or []


def _build_schema(tables: List[Dict], columns: List[Dict]) -> Dict:
    col_map: Dict[str, List[Dict]] = {}
    for row in columns:
        key = f"{row['database']}.{row['table']}"
        if key not in col_map:
            col_map[key] = []
        col_map[key].append({"name": row["name"], "type": row["type"]})

    schema = {}
    for t in tables:
        db    = t["database"]
        table = t["table_name"]
        key   = f"{db}.{table}"

        if table in SKIP_TABLES:
            continue

        cols     = col_map.get(key, [])
        time_col = _detect_time_column(cols)

        schema[key] = {
            "database":    db,
            "table":       table,
            "engine":      t.get("engine", ""),
            "columns":     cols,
            "time_column": time_col,
            "col_count":   len(cols),
        }

    return schema


def _detect_time_column(cols: List[Dict]) -> str:
    priority  = ["reqTimeSec", "StartTime", "timestamp", "time", "event_time", "created_at", "ts"]
    col_names = {c["name"].lower(): c["name"] for c in cols}

    for p in priority:
        if p.lower() in col_names:
            return col_names[p.lower()]

    for c in cols:
        if "DateTime" in c["type"] or "datetime" in c["type"].lower():
            return c["name"]

    return ""


# ============================================================
# CACHE LOAD / SAVE
# ============================================================

def _cache_is_fresh() -> bool:
    path = Path(CACHE_FILE)
    if not path.exists():
        return False
    try:
        data      = json.loads(path.read_text())
        fetched   = datetime.fromisoformat(data.get("fetched_at", "2000-01-01"))
        age_hours = (datetime.now(timezone.utc) - fetched.replace(tzinfo=timezone.utc)).total_seconds() / 3600
        return age_hours < CACHE_TTL_HOURS
    except Exception:
        return False


def _load_cache() -> Optional[Dict]:
    try:
        data = json.loads(Path(CACHE_FILE).read_text())
        return data.get("schema")
    except Exception:
        return None


def _save_cache(schema: Dict):
    payload = {
        "fetched_at":  datetime.now(timezone.utc).isoformat(),
        "table_count": len(schema),
        "schema":      schema,
    }
    Path(CACHE_FILE).write_text(json.dumps(payload, indent=2))
    logger.info(f"Schema cache saved → {CACHE_FILE} ({len(schema)} tables)")


# ============================================================
# PUBLIC API
# ============================================================

_schema_cache: Optional[Dict] = None


def get_schema(force_refresh: bool = False) -> Dict:
    """
    Returns full schema dict. Fetches from HDX if cache is missing or stale.
    Cached in memory after first load — zero I/O on subsequent calls.
    """
    global _schema_cache

    if _schema_cache and not force_refresh:
        return _schema_cache

    if not force_refresh and _cache_is_fresh():
        _schema_cache = _load_cache()
        if _schema_cache:
            logger.info(f"Schema loaded from cache ({len(_schema_cache)} tables)")
            return _schema_cache

    logger.info("Fetching schema from HDX...")
    print("\n  [Schema] Fetching table schema from HDX...")

    tables  = _fetch_tables()
    columns = _fetch_all_columns()

    if not tables or not columns:
        logger.warning("Schema fetch returned empty — using cache if available")
        cached = _load_cache()
        if cached:
            _schema_cache = cached
            return _schema_cache
        return {}

    schema = _build_schema(tables, columns)
    _save_cache(schema)
    _schema_cache = schema

    print(f"  [Schema] ✓ {len(schema)} tables cached: {list(schema.keys())}")
    return schema


# ============================================================
# TABLE DESCRIPTIONS
# Human-readable description of what each table contains.
# Used in get_table_summary_for_llm() to help LLM pick the right table.
# UPDATE THESE when your tables change or you add new ones.
# ============================================================

_TABLE_DESCRIPTIONS: Dict[str, str] = {
    "akamai.vod": (
        "Main CDN delivery logs. Per-request data for all VOD traffic. "
        "Contains: statusCode (int), reqHost, workflow, trafficType, edgeRegion, "
        "parentRegion, cp (cpcode), bytes, timeToFirstByte, cacheStatus, reqPath, "
        "country, reqTimeSec. Use for: traffic analysis, error rates, latency, "
        "cache hit rates, response code splits, top hosts, top paths.",
        "Dont query this table more than 30 minutes window"
    ),
    "akamai.origin_encoder": (
        "Origin encoder logs. Tracks requests FROM Akamai TO origin/encoder servers. "
        "Status codes are STRINGS: fStatusCode, rStatusCode (use quotes e.g. '500'). "
        "Contains: StartTime, fFwdHostname, fStatusCode, rStatusCode, fDNSTime, "
        "fTaTime, fXferTime, rStreamId, requestID. "
        "Use for: origin errors, encoder issues, ingest problems, origin latency.",
        "This we call it as MSL table or MSL Workflow table"
    ),
    "akamai.origin_other": (
        "Other origin logs for non-encoder origins. Similar structure to "
        "origin_encoder with f_ and r_ prefixed columns. "
        "Use for: non-encoder origin analysis."
    ),
    "akamai.siem": (
        "Security event logs. WAF events, attack data, bot detection, DDoS. "
        "Contains: clientIP, asn, botData, clientData, configId, continent, "
        "attackData, timestamp. Use for: security analysis, WAF events, attacks."
    ),
    "akamai.custom": (
        "This has all akamai usage data such as Aggregated API_N1, API_N2, CW metrics or cloudwrapper metrics "
        "Use for: consumptions, usage , utilization metrics questions"
    ),
    "akamai.custom_link_data": (
        "Network link capacity and utilization data. BOM, CHN, MUM link metrics. "
        "Use for: network link capacity analysis, or network link availability questions"
    ),
    "akamai.summary_vod": (
        "for aggregated or summary data. Missing raw columns like reqPath, reqHost, "
        "statusCode - do NOT use for per-request analysis.",
        "For any time duration which is greater than 30m, please use this table instead of akamai.vod"
    ),
    "akamai.summary_vod_hourly": (
        " Same limitations as summary_vod. "
        "ONLY use when user explicitly asks for hourly aggregated data.",
        "For time time duration greater than 1 day, please use this table instead of akamai.vod"
    ),
}

def get_table_summary_for_llm() -> str:
    """
    Returns a compact summary of ALL tables for the LLM table-selection step.
    Includes human-readable description + time column + all column names.
    Description tells the LLM WHAT each table is for.
    Column names tell the LLM WHAT data is available.
    """
    schema = get_schema()
    if not schema:
        return "TABLE: akamai.vod\nTime column: reqTimeSec\nColumns: workflow, statusCode, reqHost, edgeRegion, cp, bytes\n"

    lines = []
    for table_key, info in schema.items():
        time_col  = info.get("time_column", "?")
        col_names = [c["name"] for c in info.get("columns", [])]
        col_str   = ", ".join(col_names)
        desc      = _TABLE_DESCRIPTIONS.get(table_key, "")

        lines.append(f"TABLE: {table_key}")
        if desc:
            lines.append(f"  Description : {desc}")
        lines.append(f"  Time column : {time_col}")
        lines.append(f"  Columns     : {col_str}")
        lines.append("")

    return "\n".join(lines)


def get_schema_for_node1(selected_table: str) -> str:
    """
    Returns the full schema string for ONE specific table.
    Called AFTER the LLM has already chosen the table in step 1.
    """
    schema = get_schema()

    if selected_table not in schema:
        logger.warning(f"Table {selected_table} not in schema — falling back to akamai.vod")
        selected_table = "akamai.vod" if "akamai.vod" in schema else list(schema.keys())[0]

    table_info = schema[selected_table]
    time_col   = table_info.get("time_column", "reqTimeSec")
    cols       = table_info.get("columns", [])

    print(f"  [Schema] Building prompt schema for: {selected_table} ({len(cols)} cols)")

    lines = []

    lines.append(f"## TABLE FOR THIS QUERY: {selected_table}")
    lines.append(f"Time column (ALWAYS use in WHERE): {time_col}")

    # Include table description so LLM knows column semantics and value formats
    raw_desc = _TABLE_DESCRIPTIONS.get(selected_table, "")
    if isinstance(raw_desc, tuple):
        desc = " ".join(str(p) for p in raw_desc if p)
    else:
        desc = str(raw_desc) if raw_desc else ""
    if desc:
        lines.append(f"Description: {desc}")

    lines.append("")
    lines.append(f"{'Column':<45} {'Type'}")
    lines.append(f"{'-'*45} {'-'*25}")

    for col in cols:
        lines.append(f"{col['name']:<45} {col['type']}")

    lines.append("")
    lines.append(_HDX_SQL_RULES.format(time_col=time_col, table=selected_table))

    return "\n".join(lines)


def get_table_list() -> List[str]:
    return list(get_schema().keys())


def get_columns_for_table(table_key: str) -> List[Dict]:
    schema = get_schema()
    return schema.get(table_key, {}).get("columns", [])


# ============================================================
# SQL RULES
# ============================================================

_HDX_SQL_RULES = """
## SQL RULES FOR HDX (ClickHouse-compatible):

1. ALWAYS use table: {table}

2. ALWAYS filter by time using: {time_col}
   WHERE {time_col} >= toDateTime('YYYY-MM-DD HH:MM:SS')
   AND   {time_col} <= toDateTime('YYYY-MM-DD HH:MM:SS')

3. ALWAYS end query with:
   SETTINGS hdx_query_max_execution_time=60
   FORMAT JSON

4. NEVER use semicolons at end

## !! CRITICAL — RESPECT COLUMN TYPES FROM THE SCHEMA ABOVE !!

Before writing ANY filter or comparison, look up the column type in the schema.

- UInt8 / UInt16 / UInt32 / Int32 etc  → NUMBER  → col >= 500
- String / Nullable(String)             → TEXT    → col = '500'  or  col IN ('500','501')
  NEVER use >=, <=, >, < on a String column — this FAILS with a type error
- DateTime / Nullable(DateTime)         → toDateTime('YYYY-MM-DD HH:MM:SS')
- Nullable(X)                           → treat same as X above

## !! CRITICAL — COLUMN NAMES !!
Use column names EXACTLY as shown in the schema — correct case, correct spelling.
NEVER use column names from other tables. NEVER invent column names.
A wrong column name causes the query to FAIL.

## QUERY PATTERNS — always write analytical queries, never bare SELECTs:

-- Distribution / breakdown (e.g. "response code split", "by region", "top hosts")
SELECT <dimension_col>, count() AS request_count
FROM {table}
WHERE {time_col} >= toDateTime('...') AND {time_col} <= toDateTime('...')
AND <filter_col> = '<value>'
GROUP BY <dimension_col>
ORDER BY request_count DESC
LIMIT 20
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON

-- Count only (e.g. "how many", "total requests", "spike check")
SELECT count() AS total
FROM {table}
WHERE {time_col} >= toDateTime('...') AND {time_col} <= toDateTime('...')
AND <filter_col> = '<value>'
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON

-- Summary with multiple metrics (e.g. "traffic summary", "error breakdown")
SELECT
    count() AS total_requests,
    countIf(<status_col> = 'value') AS specific_count,
    avg(<numeric_col>) AS avg_value
FROM {table}
WHERE {time_col} >= toDateTime('...') AND {time_col} <= toDateTime('...')
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON
"""
