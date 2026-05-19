"""
openwebui_wrapper.py
====================
OpenAI-compatible API wrapper for the HDX LangGraph 3-node pipeline.
Designed to work with OpenWebUI hosted on Linode.

Key behaviour:
- OpenWebUI sends the full message history on every request
- We derive a stable thread_id from the conversation so LangGraph
  MemorySaver maintains state across turns for the same chat session
- thread_id = hash of the FIRST user message in the conversation
  (stable across all turns of the same chat, unique per chat)

Run:
    uvicorn openwebui_wrapper:app --host 0.0.0.0 --port 8000

OpenWebUI setup:
    Settings → Connections → Add OpenAI connection
    URL  : http://<your-linode-ip>:8000
    Key  : any string (we don't validate it)
"""

import uuid
import time
import json
import hashlib
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from agent.graph import run_agent, stream_agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hdx.wrapper")

app = FastAPI(title="HDX LangGraph — OpenAI Compatible API")

# Allow OpenWebUI (and any browser) to reach this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _derive_thread_id(body: dict, messages: list) -> str:
    """
    Derive a stable thread_id for this chat session.

    Priority:
    1. chat_id from request body  — OpenWebUI sends this, most reliable
    2. session_id from request body
    3. Hash of ALL messages combined — more unique than just first message
       so two chats starting with same first message stay separate
    4. Random UUID — last resort
    """
    # 1. Use chat_id if OpenWebUI provides it (most reliable)
    chat_id = body.get("chat_id") or body.get("chatId")
    if chat_id:
        return f"owui-{chat_id[:32]}"

    # 2. Use session_id if provided
    session_id = body.get("session_id") or body.get("sessionId")
    if session_id:
        return f"owui-{session_id[:32]}"

    # 3. Hash ALL messages combined — much more unique than first message only
    if messages:
        combined = "|".join(
            f"{m.get('role','')}:{m.get('content','')[:100]}"
            for m in messages
        )
        return "owui-" + hashlib.md5(combined.encode()).hexdigest()[:16]

    # 4. Fallback
    return "owui-" + str(uuid.uuid4())


# ============================================================
# ROUTES
# ============================================================

@app.get("/")
async def root():
    return {"status": "HDX LangGraph API running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/models")
@app.get("/models")
async def list_models():
    """OpenAI-compatible model list — OpenWebUI calls this on connect."""
    return {
        "object": "list",
        "data": [
            {
                "id": "hdxv8",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "hdx",
                "name": "HDX-React-Based",
            }
        ],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.
    Supports both streaming (SSE) and non-streaming responses.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    messages  = body.get("messages", [])
    do_stream = body.get("stream", False)

    if not messages:
        return JSONResponse({"error": "No messages provided"}, status_code=400)

    # Derive stable thread_id from conversation
    thread_id   = _derive_thread_id(body, messages)
    user_message = messages[-1]["content"]

    logger.info(f"[wrapper] thread_id={thread_id} | stream={do_stream} | query={user_message[:80]}")

    # ── STREAMING ─────────────────────────────────────────────
    if do_stream:
        async def event_generator():
            completion_id = f"chatcmpl-{uuid.uuid4()}"
            created       = int(time.time())
            try:
                async for token in stream_agent(user_message, thread_id=thread_id):
                    chunk = {
                        "id":      completion_id,
                        "object":  "chat.completion.chunk",
                        "created": created,
                        "model":   "hdx-langgraph",
                        "choices": [
                            {
                                "index":        0,
                                "delta":        {"content": token},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield {"data": json.dumps(chunk)}

                # Send final chunk with finish_reason=stop
                final_chunk = {
                    "id":      completion_id,
                    "object":  "chat.completion.chunk",
                    "created": created,
                    "model":   "hdx-langgraph",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield {"data": json.dumps(final_chunk)}
                yield {"data": "[DONE]"}

            except Exception as e:
                logger.error(f"[wrapper] stream error: {e}")
                error_chunk = {
                    "id":      completion_id,
                    "object":  "chat.completion.chunk",
                    "created": created,
                    "model":   "hdx-langgraph",
                    "choices": [{"index": 0, "delta": {"content": f"\n\n❌ Error: {e}"}, "finish_reason": "stop"}],
                }
                yield {"data": json.dumps(error_chunk)}
                yield {"data": "[DONE]"}

        return EventSourceResponse(event_generator())

    # ── NON-STREAMING ─────────────────────────────────────────
    try:
        text = await run_agent(user_message, thread_id=thread_id)
        return {
            "id":      f"chatcmpl-{uuid.uuid4()}",
            "object":  "chat.completion",
            "created": int(time.time()),
            "model":   "hdx-langgraph",
            "choices": [
                {
                    "index":        0,
                    "message":      {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens":     0,
                "completion_tokens": 0,
                "total_tokens":      0,
            },
        }
    except Exception as e:
        logger.error(f"[wrapper] run error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/schema", response_class=HTMLResponse)
async def view_schema():
    """View cached HDX table schema in browser."""
    import json
    from pathlib import Path

    cache_file = Path("/root/hdx-v6/hdx_schema_cache.json")
    if not cache_file.exists():
        return {"error": "Schema cache not found — run a query first"}

    data = json.loads(cache_file.read_text())
    schema = data.get("schema", {})
    fetched_at = data.get("fetched_at", "unknown")

    html = f"<html><body style='font-family:monospace;padding:20px'>"
    html += f"<h2>HDX Schema Cache</h2>"
    html += f"<p>Fetched at: {fetched_at} | Tables: {len(schema)}</p>"

    for table, info in schema.items():
        html += f"<h3 style='color:#0066cc'>{table}</h3>"
        html += f"<p>Time column: <b>{info.get('time_column','?')}</b> | Columns: {info.get('col_count',0)}</p>"
        html += "<table border='1' cellpadding='4' style='border-collapse:collapse'>"
        html += "<tr style='background:#eee'><th>Column</th><th>Type</th></tr>"
        for col in info.get("columns", []):
            html += f"<tr><td>{col['name']}</td><td>{col['type']}</td></tr>"
        html += "</table><br>"

    html += "</body></html>"
    return HTMLResponse(html)
