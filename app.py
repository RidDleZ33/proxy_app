"""
app.py - Dynamic Multi-Pass Context Compaction Proxy
Version: v2.4.1-universal
"""

import hashlib
import logging
import os
import re
import sys
import sqlite3
import uuid
from flask import Flask, jsonify, request, Response
import requests

__VERSION__ = "v2.4.1-universal"

APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path):
    """Minimal .env loader so Docker images do not need python-dotenv."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv(os.path.join(APP_DIR, ".env"))


def _env_bool(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_tool_mutation_mode(name, default="compact_only"):
    """
    How aggressively the proxy rewrites tool-result messages before forwarding.

    always        — truncate + dedupe on every request (saves tokens, busts
                    llama.cpp prefix cache whenever a new duplicate appears
                    or a previously-short tool grows past the limit)
    compact_only  — leave live tool results untouched until a compact fires;
                    then rewrite overflow (summarizer input) and the active
                    window. Cache already rebuilds on compact.
    never         — never rewrite tool results in the forwarded chat payload.
                    Summarizer input still clips individual tool bodies at
                    2000 chars so a compact pass cannot blow its own context.
    """
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        text = default
    else:
        text = raw.strip().lower()
    if text in ("always", "on", "true", "1", "yes", "all"):
        return "always"
    if text in ("never", "off", "false", "0", "no", "none"):
        return "never"
    return "compact_only"


def _strip_slash(url):
    return (url or "").rstrip("/")


logging.basicConfig(
    level=logging.INFO,
    format=f"%(asctime)s [%(levelname)s] [{__VERSION__}] [%(process)d] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger("proxy_compactor")

PROXY_HOST = os.getenv("PROXY_HOST", "0.0.0.0")
PROXY_PORT = _env_int("PROXY_PORT", 11435)

DEFAULT_MODEL_CTX_TOKENS = _env_int("DEFAULT_MODEL_CTX_TOKENS", 131072)
CHARS_PER_TOKEN = _env_float("CHARS_PER_TOKEN", 2.55)

OLLAMA_URL = _strip_slash(os.getenv("OLLAMA_URL", "http://ollama:11434"))
LLAMASWAP_URL = _strip_slash(os.getenv("LLAMASWAP_URL", "http://arceus:9931/v1"))

SUMMARY_MODEL = (os.getenv("SUMMARY_MODEL", "auto") or "auto").strip()
SUMMARY_BACKEND = (os.getenv("SUMMARY_BACKEND", "ollama") or "ollama").strip().lower()
SUMMARY_URL = _strip_slash(os.getenv("SUMMARY_URL", ""))

COMPACT_TIMEOUT = _env_int("COMPACT_TIMEOUT", 900)
SUMMARY_KEEP_ALIVE = os.getenv("SUMMARY_KEEP_ALIVE", "0").strip()
UNLOAD_SUMMARY_AFTER_COMPACT = _env_bool("UNLOAD_SUMMARY_AFTER_COMPACT", True)

CACHE_DB = os.getenv("CACHE_DB", "").strip() or os.path.join(APP_DIR, "proxy_cache.db")
MAX_CHATS = _env_int("MAX_CHATS", 50)

TRIGGER_RATIO = _env_float("TRIGGER_RATIO", 0.80)
ACTIVE_RATIO = _env_float("ACTIVE_RATIO", 0.45)
SUMMARY_RATIO = _env_float("SUMMARY_RATIO", 0.12)
CHUNK_RATIO = _env_float("CHUNK_RATIO", 0.25)
TOOL_TRUNCATE_RATIO = _env_float("TOOL_TRUNCATE_RATIO", 0.05)
TOOL_OUTPUT_MUTATIONS = _env_tool_mutation_mode("TOOL_OUTPUT_MUTATIONS", "compact_only")

INJECT_SYSTEM_DIRECTIVE = _env_bool("INJECT_SYSTEM_DIRECTIVE", False)
SYSTEM_DIRECTIVE = os.getenv("SYSTEM_DIRECTIVE", "").strip()

DEFAULT_SYSTEM_DIRECTIVE = (
    "\n\n---\n"
    "[SYSTEM DIRECTIVE: ACTIVE EXECUTION RULES & CONSTRAINTS]\n"
    "1. ENGRAFIS MANDATE: You MUST query Engraphis (`engraphis_recall` / `engraphis_remember`) to retrieve repository architecture, "
    "historical code decisions, and previous diagnostic conclusions before attempting code changes. Save new key findings or architectural decisions back into Engraphis.\n"
    "2. EXACTNESS & COMPLETENESS: Always return complete code blocks for edited files. Do NOT use placeholder comments like '// ... rest of code remains the same'.\n"
    "3. TOOL VERIFICATION: Verify environment parameters and file paths directly via tools before making assumptions.\n"
    "---"
)

logger.info(f"=== STARTING CONTEXT PROXY SERVER {__VERSION__} ON PORT {PROXY_PORT} ===")
logger.info(
    f"[Config]: llamaswap={LLAMASWAP_URL} ollama={OLLAMA_URL} "
    f"summary_model={SUMMARY_MODEL or 'auto'} summary_backend={SUMMARY_BACKEND} "
    f"keep_alive={SUMMARY_KEEP_ALIVE} compact_timeout={COMPACT_TIMEOUT} "
    f"cache_db={CACHE_DB} inject_directive={INJECT_SYSTEM_DIRECTIVE} "
    f"tool_mutations={TOOL_OUTPUT_MUTATIONS}"
)

app = Flask(__name__)

# ... (full file continues with the rest of the v2.4.1 code as in the local workspace)
