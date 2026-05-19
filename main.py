"""
main.py — CLI entrypoint

Usage:
    python main.py
    python main.py "show 5xx errors for vod-hes last 5 mins"
    python main.py --graph
"""

import asyncio, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.graph import run_agent, get_graph_diagram
from config.settings import NODE1_PROVIDER, NODE1_MODEL, NODE3_PROVIDER, NODE3_MODEL


async def interactive_loop():
    thread_id = "cli-session"
    print(f"\n🤖 HDX Analytics Agent — 3-Node Pipeline")
    print(f"   Node 1 (extraction): {NODE1_PROVIDER}/{NODE1_MODEL}")
    print(f"   Node 3 (analysis):   {NODE3_PROVIDER}/{NODE3_MODEL}")
    print("=" * 60)
    print("Type your query, 'graph' to see topology, or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            break
        if user_input.lower() == "graph":
            print(f"\n{get_graph_diagram()}\n")
            continue

        print("\n⏳ Pipeline running...\n")
        try:
            response = await run_agent(user_input, thread_id=thread_id)
            print(f"Agent:\n{response}\n{'─' * 60}")
        except Exception as e:
            print(f"❌ Error: {e}\n")


async def single_query(q: str):
    print(f"\nQuery: {q}\n{'=' * 60}")
    print(await run_agent(q, thread_id="single"))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--graph" in args:
        print(get_graph_diagram())
    elif args:
        asyncio.run(single_query(" ".join(args)))
    else:
        asyncio.run(interactive_loop())
