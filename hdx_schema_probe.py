"""
hdx_schema_probe.py
===================
Run this on your Linode to see what schema info HDX exposes.

Usage:
    python hdx_schema_probe.py

It will try 4 queries in sequence and print what each returns.
This tells us exactly what we can use for schema discovery.
"""

import os, json, requests
from dotenv import load_dotenv

load_dotenv()

HDX_URL   = os.getenv("HDX_URL",   "https://viacom18.trafficpeak.live/query")
HDX_TOKEN = os.getenv("HDX_TOKEN", "")
HDX_ADMIN_COMMENT = os.getenv("HDX_ADMIN_COMMENT", "")

headers = {
    "Authorization": f"Bearer {HDX_TOKEN}",
    "Content-Type":  "application/json",
    "Accept":        "application/json",
}

def run(label, sql):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"SQL:\n{sql}\n")
    sql_final = sql
    if HDX_ADMIN_COMMENT and "hdx_query_admin_comment" not in sql:
        sql_final = sql.replace(
            "SETTINGS hdx_query_max_execution_time=60",
            f"SETTINGS hdx_query_max_execution_time=60,\n  hdx_query_admin_comment='{HDX_ADMIN_COMMENT}'"
        )
    resp = requests.post(HDX_URL, headers=headers, data=sql_final, timeout=30)
    if resp.status_code == 200:
        data = resp.json()
        print(f"✓ Rows returned: {data.get('rows', '?')}")
        print(json.dumps(data.get("data", data)[:10], indent=2))
    else:
        print(f"✗ HTTP {resp.status_code}: {resp.text[:300]}")


# 1 — List all databases
run("1. List databases", """
SELECT name FROM system.databases
ORDER BY name
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON
""")

# 2 — List all tables across all databases
run("2. List all tables", """
SELECT database, name, engine
FROM system.tables
WHERE database NOT IN ('system', 'information_schema', 'INFORMATION_SCHEMA')
ORDER BY database, name
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON
""")

# 3 — Get columns for akamai.vod (our known table)
run("3. Columns for akamai.vod", """
SELECT name, type, comment
FROM system.columns
WHERE database = 'akamai' AND table = 'vod'
ORDER BY position
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON
""")

# 4 — Get columns for ALL non-system tables
run("4. All columns across all tables", """
SELECT database, table, name, type
FROM system.columns
WHERE database NOT IN ('system', 'information_schema', 'INFORMATION_SCHEMA')
ORDER BY database, table, position
SETTINGS hdx_query_max_execution_time=60
FORMAT JSON
""")
