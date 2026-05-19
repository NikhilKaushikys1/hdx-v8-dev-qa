"""
ui/app.py — Chainlit web UI

Run:
    chainlit run ui/app.py --host 0.0.0.0 --port 8080
"""

import sys, os, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chainlit as cl
from agent.graph import stream_agent, get_graph_diagram
from config.settings import NODE1_PROVIDER, NODE1_MODEL, NODE3_PROVIDER, NODE3_MODEL


@cl.on_chat_start
async def on_chat_start():
    thread_id = str(uuid.uuid4())
    cl.user_session.set("thread_id", thread_id)

    await cl.Message(
        content=(
            f"👋 **HDX Analytics Agent** ready!\n\n"
            f"🔵 **Node 1** (extraction): `{NODE1_PROVIDER} / {NODE1_MODEL}`\n"
            f"🟢 **Node 3** (analysis):   `{NODE3_PROVIDER} / {NODE3_MODEL}`\n\n"
            "**Examples:**\n"
            "- *Show top 10 edge regions with 5xx errors for vod-hes last 5 mins*\n"
            "- *Analyze 503s from 2026-02-26 05:20 to 05:23 UTC*\n"
            "- *Now filter those results by edgeRegion 35334*  ← follow-up with context\n"
            "- *Which CPCodes are most impacted?*  ← context-aware follow-up\n\n"
            "💡 Type `graph` to see the pipeline topology."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    thread_id: str = cl.user_session.get("thread_id", "default")

    if message.content.strip().lower() == "graph":
        await cl.Message(content=f"```\n{get_graph_diagram()}\n```").send()
        return

    # Show step indicators while pipeline runs
    async with cl.Step(name="🔵 Node 1 — Extracting parameters...") as step1:
        step1.output = "Parsing your query with LLM..."

    msg = cl.Message(content="")
    await msg.send()

    full_response = ""
    try:
        async for chunk in stream_agent(message.content, thread_id=thread_id):
            full_response += chunk
            await msg.stream_token(chunk)
    except Exception as e:
        full_response = f"❌ Error: {str(e)}"
        await msg.stream_token(full_response)

    await msg.update()
