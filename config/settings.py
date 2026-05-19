"""
config/settings.py
==================
Central config. Each node reads its own LLM provider/model.
Change NODE1_PROVIDER / NODE3_PROVIDER in .env to swap models per node.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Anthropic ─────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── OpenAI-compatible (LM Studio, vLLM, Groq, Together) ──────────────────────
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "http://localhost:1234/v1")
OPENAI_COMPAT_API_KEY  = os.getenv("OPENAI_COMPAT_API_KEY", "not-needed")

# ── Node-level LLM config ─────────────────────────────────────────────────────
# NODE 1 — Parameter extraction
# Recommended OSS: mistral:7b, qwen2.5:7b, llama3.1:8b
NODE1_PROVIDER = os.getenv("NODE1_PROVIDER", "anthropic")
NODE1_MODEL    = os.getenv("NODE1_MODEL", "claude-sonnet-4-20250514")
NODE1_BASE_URL = os.getenv("NODE1_BASE_URL", OLLAMA_BASE_URL)

# NODE 3 — Analysis & response generation
# Recommended OSS: llama3.1:70b, mixtral:8x7b, deepseek-r1:7b
NODE3_PROVIDER = os.getenv("NODE3_PROVIDER", "anthropic")
NODE3_MODEL    = os.getenv("NODE3_MODEL", "claude-sonnet-4-20250514")
NODE3_BASE_URL = os.getenv("NODE3_BASE_URL", OLLAMA_BASE_URL)

# ── HDX ───────────────────────────────────────────────────────────────────────
HDX_URL   = os.getenv("HDX_URL", "https://viacom18.trafficpeak.live/query")
HDX_TOKEN = os.getenv("HDX_TOKEN", "")

# ── Agent ─────────────────────────────────────────────────────────────────────
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "10"))
AGENT_TEMPERATURE    = float(os.getenv("AGENT_TEMPERATURE", "0.0"))
