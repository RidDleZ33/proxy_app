"""
app.py - Dynamic Multi-Pass Context Compaction Proxy
Version: v2.4.5-universal
"""

import hashlib
import json
import logging
import os
import re
import sys
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from flask import Flask, jsonify, request, Response
import requests

__VERSION__ = "v2.5.0-experimental-pins"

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


def _env_tool_mutation_mode(name, default="always"):
    """
    How aggressively the proxy rewrites tool-result messages before forwarding.

    always        — truncate + dedupe on every request. Truncation is
                    deterministic (same body + limit always yields the same
                    head/banner/tail), so repeated truncation of the same
                    oversized tool result does not invalidate the llama.cpp
                    prefix cache. Cache only rebuilds if a previously-short
                    tool later crosses the limit, or if dedupe rewrites an
                    earlier message.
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


class MultiLineFormatter(logging.Formatter):
    """Keep multi-line log records readable by prefixing continuation lines."""

    def format(self, record):
        # Preserve the original message (including any embedded newlines)
        formatted = super().format(record)
        if "\n" not in formatted:
            return formatted
        lines = formatted.split("\n")
        # Derive a stable prefix from the first line (timestamp + level + version + pid)
        first = lines[0]
        # Find the end of the common header (up to the last "] " before the message)
        idx = first.rfind("] ")
        if idx == -1:
            prefix = ""
        else:
            prefix = first[: idx + 2]
        cont = " " * max(0, len(prefix) - 2) + "| "
        out = [lines[0]]
        for line in lines[1:]:
            out.append(cont + line)
        return "\n".join(out)


_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(
    MultiLineFormatter(
        fmt=f"%(asctime)s [%(levelname)s] [{__VERSION__}] [%(process)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
)
logging.basicConfig(
    level=logging.INFO,
    handlers=[_handler],
    force=True,
)
logger = logging.getLogger("proxy_compactor")

def _log_block(level, title, text, max_chars=1200):
    """Log a potentially multi-line block in a readable way (truncated)."""
    if not text:
        logger.log(level, f"{title}: (empty)")
        return
    text = str(text)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n...[truncated, {len(text)} chars total]..."
    # Ensure we always have real newlines for the formatter to pick up
    logger.log(level, f"{title}:\n{text}")



PROXY_HOST = os.getenv("PROXY_HOST", "0.0.0.0")
PROXY_PORT = _env_int("PROXY_PORT", 11435)

DEFAULT_MODEL_CTX_TOKENS = _env_int("DEFAULT_MODEL_CTX_TOKENS", 131072)
CHARS_PER_TOKEN = _env_float("CHARS_PER_TOKEN", 2.55)

OLLAMA_URL = _strip_slash(os.getenv("OLLAMA_URL", "http://ollama:11434"))
LLAMASWAP_URL = _strip_slash(os.getenv("LLAMASWAP_URL", "http://arceus:9931/v1"))

SUMMARY_MODEL = (os.getenv("SUMMARY_MODEL", "auto") or "auto").strip()
SUMMARY_BACKEND = (os.getenv("SUMMARY_BACKEND", "ollama") or "ollama").strip().lower()
SUMMARY_URL = _strip_slash(os.getenv("SUMMARY_URL", ""))
# Context window of the summarizer model. Compact bites are sized against this,
# not the main chat model's window. Default is conservative for 7B/3B models.
SUMMARY_CTX_TOKENS = _env_int("SUMMARY_CTX_TOKENS", 8192)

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
# Absolute ceilings (tokens) on the ratio-derived budgets.
# Ratios still scale with num_ctx; these stop a very large KV from producing
# absurd values. Converted to chars via CHARS_PER_TOKEN at use time.
# 0 = no cap. Defaults leave ~128k behavior unchanged and start clamping
# around 256k–1M.
MAX_ACTIVE_TOKENS = _env_int("MAX_ACTIVE_TOKENS", 120000)
MAX_SUMMARY_TOKENS = _env_int("MAX_SUMMARY_TOKENS", 32000)
MAX_CHUNK_TOKENS = _env_int("MAX_CHUNK_TOKENS", 48000)
MAX_TOOL_TRUNCATE_TOKENS = _env_int("MAX_TOOL_TRUNCATE_TOKENS", 12000)
MAX_PINS_TOKENS = _env_int("MAX_PINS_TOKENS", 8000)
TOOL_OUTPUT_MUTATIONS = _env_tool_mutation_mode("TOOL_OUTPUT_MUTATIONS", "always")

INJECT_SYSTEM_DIRECTIVE = _env_bool("INJECT_SYSTEM_DIRECTIVE", False)
SYSTEM_DIRECTIVE = os.getenv("SYSTEM_DIRECTIVE", "").strip()

# Experimental: model-emitted bookmarks / pins
PINS_ENABLED = _env_bool("PINS_ENABLED", True)
PINS_RATIO = _env_float("PINS_RATIO", 0.05)
MAX_PIN_CHARS = _env_int("MAX_PIN_CHARS", 4000)
INJECT_BOOKMARK_DIRECTIVE = _env_bool("INJECT_BOOKMARK_DIRECTIVE", True)

# Freeze the base system prompt on the first turn of a chat. Later turns
# reuse the stored copy so a client that mutates the system message
# (Open WebUI memory injection, etc.) cannot break the prefix cache.
FREEZE_SYSTEM_PROMPT = _env_bool("FREEZE_SYSTEM_PROMPT", True)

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
    f"summary_ctx={SUMMARY_CTX_TOKENS} keep_alive={SUMMARY_KEEP_ALIVE} compact_timeout={COMPACT_TIMEOUT} "
    f"cache_db={CACHE_DB} inject_directive={INJECT_SYSTEM_DIRECTIVE} "
    f"pins_enabled={PINS_ENABLED} tool_mutations={TOOL_OUTPUT_MUTATIONS} "
    f"freeze_system={FREEZE_SYSTEM_PROMPT}"
)

app = Flask(__name__)


def _get_db_connection():
    conn = sqlite3.connect(CACHE_DB, timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _ensure_cache_table():
    conn = _get_db_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_cache (
                root_hash TEXT PRIMARY KEY,
                summary TEXT,
                last_anchor TEXT,
                pins TEXT,
                frozen_system TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Migration for existing DBs created before pins column
        try:
            conn.execute("ALTER TABLE chat_cache ADD COLUMN pins TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        try:
            conn.execute("ALTER TABLE chat_cache ADD COLUMN frozen_system TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        conn.commit()
    finally:
        conn.close()


_ensure_cache_table()


def get_or_create_chat_state(root_hash):
    conn = _get_db_connection()
    try:
        cursor = conn.execute(
            "SELECT summary, last_anchor, pins, frozen_system FROM chat_cache WHERE root_hash = ?",
            (root_hash,),
        )
        row = cursor.fetchone()
        if row:
            pins_raw = row[2] or "[]"
            try:
                pins = json.loads(pins_raw) if pins_raw else []
                if not isinstance(pins, list):
                    pins = []
            except (json.JSONDecodeError, TypeError):
                pins = []
            return {
                "summary": row[0] or "",
                "last_anchor": row[1],
                "pins": pins,
                "frozen_system": row[3],
            }
        return {"summary": "", "last_anchor": None, "pins": [], "frozen_system": None}
    finally:
        conn.close()


def update_chat_state(root_hash, summary, last_anchor, pins=None, frozen_system=None):
    """Single IMMEDIATE transaction so two in-flight turns cannot split summary vs anchor vs pins."""
    if pins is None:
        pins = []
    pins_json = json.dumps(pins, ensure_ascii=False)
    conn = _get_db_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        # Preserve an existing frozen_system if the caller did not pass one.
        if frozen_system is None:
            cur = conn.execute(
                "SELECT frozen_system FROM chat_cache WHERE root_hash = ?",
                (root_hash,),
            )
            existing = cur.fetchone()
            if existing:
                frozen_system = existing[0]
        conn.execute(
            "INSERT OR REPLACE INTO chat_cache (root_hash, summary, last_anchor, pins, frozen_system, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (root_hash, summary, last_anchor, pins_json, frozen_system),
        )
        conn.execute(
            """
            DELETE FROM chat_cache WHERE root_hash NOT IN (
                SELECT root_hash FROM (
                    SELECT root_hash FROM chat_cache ORDER BY updated_at DESC LIMIT ?
                )
            )
            """,
            (MAX_CHATS,),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


HEADER_SUMMARY = (
    "\n\n--- [SYSTEM NOTICE: PERSISTENT EXECUTION STATE SUMMARY] ---\n"
    "The following is an anchored, structured summary of historical events prior to the active context window:\n"
)

HEADER_ACTIVE = (
    "\n\n--- [SYSTEM NOTICE: ACTIVE WORKING CONTEXT] ---\n"
    "The following recent context is 100% untouched and contains all active reasoning logs, tool calls, and environment outputs:\n"
)

HEADER_PINS = (
    "\n\n--- [SYSTEM NOTICE: PINNED BOOKMARKS] ---\n"
    "The following excerpts were bookmarked by the assistant and applied at the last context compaction. "
    "They are authoritative until the next compaction.\n"
    "Pins and unpins you emit now are recorded in the conversation but are NOT applied until the next compaction. "
    "An <unpin> you see later in the history means that pin is no longer wanted and will be removed at the next compaction.\n\n"
)

BOOKMARK_DIRECTIVE = (
    "\n\n---\n"
    "[SYSTEM DIRECTIVE: BOOKMARK / PIN CAPABILITY]\n"
    "You may preserve critical excerpts at full fidelity across context compaction by emitting markers:\n"
    "  <bookmark id=\"short-stable-name\">exact text, code, error, schema, or decision to keep</bookmark>\n"
    "  <unpin id=\"short-stable-name\"/>\n"
    "Timing: markers are applied only at the next compaction. Until then the current pin set above stays exactly as it is, "
    "and your new bookmarks/unpins remain visible in the conversation. After compaction, bookmarked excerpts are injected here "
    "and unpinned ones are gone. Use pins for things you will still need after the history is summarized "
    "(API shapes, confirmed constraints, key file contents, ruling-out decisions). Do not over-pin.\n"
)

# Regexes for model-emitted markers
_BOOKMARK_RE = re.compile(
    r"<bookmark(?:\s+id=[\"']([^\"']+)[\"'])?\s*>(.*?)</bookmark>",
    re.DOTALL | re.IGNORECASE,
)
_UNPIN_RE = re.compile(
    r"<unpin(?:\s+id=[\"']([^\"']+)[\"'])?\s*/?>",
    re.IGNORECASE,
)


def strip_proxy_injections(system_content):
    """Remove blocks this proxy previously injected so they are not doubled
    when the client echoes the cleaned payload back.
    Returns (cleaned_content, embedded_anchor_or_None).
    """
    text = system_content if isinstance(system_content, str) else str(system_content or "")
    embedded = None
    m = re.search(r"<!--\s*proxy-anchor:([0-9a-fA-F]+)\s*-->", text)
    if m:
        embedded = m.group(1)
        text = text[: m.start()] + text[m.end() :]

    def _cut_from(marker):
        nonlocal text
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]

    _cut_from("--- [SYSTEM NOTICE: PERSISTENT EXECUTION STATE SUMMARY] ---")
    _cut_from("--- [SYSTEM NOTICE: PINNED BOOKMARKS] ---")
    _cut_from("[SYSTEM DIRECTIVE: BOOKMARK / PIN CAPABILITY]")
    _cut_from("[SYSTEM DIRECTIVE: ACTIVE EXECUTION RULES")
    return text.rstrip(), embedded


def strip_active_banner(content):
    if not isinstance(content, str):
        return content
    marker = "--- [SYSTEM NOTICE: ACTIVE WORKING CONTEXT] ---"
    idx = content.find(marker)
    if idx == -1:
        return content
    # Drop the banner and the following explanatory line.
    rest = content[idx + len(marker) :]
    nl = rest.find("\n")
    if nl != -1:
        rest = rest[nl + 1 :]
        if rest.startswith("The following recent context"):
            nl2 = rest.find("\n")
            rest = rest[nl2 + 1 :] if nl2 != -1 else ""
    return rest.lstrip("\n")
    return hashlib.md5(content.encode("utf-8")).hexdigest()[:8]


def _pin_id_from_content(content):
    return hashlib.md5(content.encode("utf-8")).hexdigest()[:8]


def extract_and_apply_markers(messages, existing_pins):
    """
    Scan assistant messages for <bookmark> and <unpin> markers.
    Returns (updated_pins, markers_found).
    Markers are left in the messages; caller decides whether to strip them.
    """
    if not PINS_ENABLED:
        return existing_pins, False

    pins = list(existing_pins or [])
    pins_by_id = {p.get("id"): p for p in pins if isinstance(p, dict) and p.get("id")}
    found = False
    now = datetime.now(timezone.utc).isoformat()

    for msg in messages or []:
        if msg.get("role") != "assistant":
            continue
        content = str(msg.get("content") or "")
        if not content:
            continue

        # Unpins first
        for m in _UNPIN_RE.finditer(content):
            pin_id = (m.group(1) or "").strip()
            if pin_id and pin_id in pins_by_id:
                del pins_by_id[pin_id]
                found = True

        # Bookmarks
        for m in _BOOKMARK_RE.finditer(content):
            pin_id = (m.group(1) or "").strip()
            pin_content = (m.group(2) or "").strip()
            if not pin_content:
                continue
            if len(pin_content) > MAX_PIN_CHARS:
                pin_content = pin_content[:MAX_PIN_CHARS] + "\n...[pin truncated]"
                logger.warning(f"[Pins]: bookmark truncated to {_tok(MAX_PIN_CHARS)} tokens")
            if not pin_id:
                pin_id = _pin_id_from_content(pin_content)
            pins_by_id[pin_id] = {
                "id": pin_id,
                "content": pin_content,
                "created": now,
                "source_hash": hashlib.md5(
                    f"{msg.get('role','')}:{content}".encode("utf-8")
                ).hexdigest()[:12],
            }
            found = True

    updated = list(pins_by_id.values())
    # Stable order: by created then id
    updated.sort(key=lambda p: (p.get("created") or "", p.get("id") or ""))
    return updated, found


def format_pins(pins, budget_chars):
    """Render pins for injection, respecting a character budget. Drops oldest if over."""
    if not pins:
        return ""
    lines = []
    total = 0
    kept = []
    # Prefer newer pins when over budget (reverse chronological)
    for pin in reversed(pins):
        block = f"### pin:{pin.get('id', '?')}\n{pin.get('content', '')}\n"
        if total + len(block) > budget_chars and kept:
            break
        kept.append(pin)
        total += len(block)
    kept.reverse()  # restore chronological
    for pin in kept:
        lines.append(f"### pin:{pin.get('id', '?')}\n{pin.get('content', '')}")
    if len(kept) < len(pins):
        lines.append(f"\n...[{len(pins) - len(kept)} older pin(s) omitted for budget]...")
    return "\n\n".join(lines)


def strip_markers_from_messages(messages):
    """Remove bookmark/unpin tags from assistant content so they are not shown to the user (optional)."""
    if not PINS_ENABLED:
        return messages
    out = []
    for m in messages or []:
        msg = dict(m)
        if msg.get("role") == "assistant":
            content = str(msg.get("content") or "")
            content = _BOOKMARK_RE.sub("", content)
            content = _UNPIN_RE.sub("", content)
            # collapse leftover blank lines a bit
            content = re.sub(r"\n{3,}", "\n\n", content).strip()
            msg["content"] = content
        out.append(msg)
    return out


def backend_from_path(path):
    """Chat backend is the door the client used, not the model name."""
    path = "/" + (path or "").lstrip("/")
    if path == "/v1/transform":
        return "llamaswap"
    if path.startswith("/api/"):
        return "ollama"
    return "llamaswap"


def llamaswap_chat_url():
    base = LLAMASWAP_URL
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/v1/chat/completions"


def llamaswap_root():
    base = LLAMASWAP_URL
    if base.endswith("/v1"):
        return base[: -len("/v1")]
    return base


def resolve_compact_target(chat_backend, chat_model):
    """
    Named SUMMARY_MODEL -> SUMMARY_BACKEND (or SUMMARY_URL).
    auto / empty -> live chat model on the same backend the client hit.
    """
    named = SUMMARY_MODEL.lower() not in ("", "auto")
    if named:
        backend = SUMMARY_BACKEND if SUMMARY_BACKEND in ("ollama", "llamaswap") else "ollama"
        model = SUMMARY_MODEL
        url_override = SUMMARY_URL or None
        return backend, model, url_override

    model = chat_model or None
    if not model or str(model).lower() in ("", "auto"):
        logger.warning(
            "[Compactor]: SUMMARY_MODEL=auto but no chat model available. "
            "Skipping compaction."
        )
        return chat_backend, None, None
    return chat_backend, model, None


def compact_http_timeout():
    if COMPACT_TIMEOUT <= 0:
        return None
    return COMPACT_TIMEOUT


def normalize_keep_alive(value):
    """Accept 0, 5, 5m, -1. Empty -> None (backend default)."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return text


def calculate_dynamic_thresholds(body):
    options = body.get("options", {}) if isinstance(body.get("options"), dict) else {}
    raw_ctx = body.get("num_ctx") or options.get("num_ctx") or DEFAULT_MODEL_CTX_TOKENS
    try:
        num_ctx = int(raw_ctx)
    except (TypeError, ValueError):
        num_ctx = DEFAULT_MODEL_CTX_TOKENS

    total_ctx_chars = num_ctx * CHARS_PER_TOKEN
    trigger_chars = int(total_ctx_chars * TRIGGER_RATIO)
    target_active_chars = _cap_tokens(int(total_ctx_chars * ACTIVE_RATIO), MAX_ACTIVE_TOKENS, "active")
    summary_budget_chars = _cap_tokens(
        max(1000, int(total_ctx_chars * SUMMARY_RATIO)), MAX_SUMMARY_TOKENS, "summary"
    )
    chunk_limit_chars = _cap_tokens(int(total_ctx_chars * CHUNK_RATIO), MAX_CHUNK_TOKENS, "chunk")
    tool_truncate_limit = _cap_tokens(
        int(total_ctx_chars * TOOL_TRUNCATE_RATIO), MAX_TOOL_TRUNCATE_TOKENS, "tool_truncate"
    )
    return num_ctx, trigger_chars, target_active_chars, summary_budget_chars, chunk_limit_chars, tool_truncate_limit


def _tok(chars):
    """Log helper: characters -> approximate tokens."""
    try:
        return int(abs(chars) / CHARS_PER_TOKEN)
    except (TypeError, ZeroDivisionError):
        return 0


def _cap_tokens(value_chars, cap_tokens, label):
    """Apply an absolute token ceiling. 0 or negative cap means no limit."""
    if not cap_tokens or cap_tokens <= 0:
        return value_chars
    cap_chars = int(cap_tokens * CHARS_PER_TOKEN)
    if value_chars > cap_chars:
        logger.info(
            f"[Budget Cap]: {label} ~{_tok(value_chars)} tokens clamped to {cap_tokens}"
        )
        return cap_chars
    return value_chars


def estimate_length(msg):
    content = msg.get("content")
    content_len = 0
    if isinstance(content, str):
        content_len += len(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                content_len += len(str(block.get("text", "")))
                if block.get("image_url") or block.get("type") in ("image_url", "image", "input_image"):
                    content_len += 2048
            else:
                content_len += len(str(block))
    elif content is not None:
        content_len += len(str(content))
    if "images" in msg and msg.get("images"):
        content_len += 2048 * len(msg.get("images") or [])
    if "tool_calls" in msg:
        content_len += len(str(msg["tool_calls"]))
    return content_len


def strip_think_tags(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


def sanitize_tool_outputs(messages, max_tool_limit):
    """Truncate oversized tool bodies. Idempotent: a body that already carries
    the truncation banner is left as-is, so an echoed cleaned payload does not
    get cut again and the prefix stays stable.

    Returns messages. Logs index, sizes, and a source hash for each cut.
    """
    sanitized = []
    truncated_count = 0
    details = []
    banner = "[SYSTEM WARNING: TOOL OUTPUT EXCEEDED SAFETY LIMIT."
    for idx, m in enumerate(messages):
        msg = dict(m)
        role = msg.get("role")
        if role == "tool" or "tool_call_id" in msg:
            content = str(msg.get("content", ""))
            if banner in content:
                sanitized.append(msg)
                continue
            if len(content) > max_tool_limit:
                half_limit = max_tool_limit // 2
                head = content[:half_limit]
                tail = content[-half_limit:]
                removed = len(content) - max_tool_limit
                new_content = (
                    f"{head}\n\n"
                    f"{banner} "
                    f"TRUNCATED {removed} CHARACTERS FROM THE MIDDLE.]\n\n"
                    f"{tail}"
                )
                msg["content"] = new_content
                truncated_count += 1
                details.append((
                    idx,
                    len(content),
                    len(new_content),
                    hashlib.md5(content.encode("utf-8")).hexdigest()[:8],
                ))
        sanitized.append(msg)
    if truncated_count:
        bits = ", ".join(
            f"idx={i} in={_tok(a)}tok out={_tok(b)}tok src={h}"
            for i, a, b, h in details
        )
        logger.info(
            f"[Tool Guard]: Truncated {truncated_count} massive tool response(s): {bits}"
        )
    return sanitized


def deduplicate_tool_outputs(messages, prune_older=False):
    """
    Collapse identical tool bodies.

    Default (prune_older=False): walk oldest → newest. The first copy of a
    body is kept verbatim; later duplicates are replaced.

    Only call this on a compact path. Rewriting a tool message that was
    already forwarded invalidates the prefix cache.

    prune_older=True: walk newest → oldest and rewrite earlier copies. Use this
    only on a compact path, where the prefix is rebuilt anyway.
    """
    seen_signatures = set()
    sanitized = []
    pruned_count = 0
    iterable = reversed(messages) if prune_older else messages
    for msg in iterable:
        m = dict(msg)
        if m.get("role") == "tool":
            content = str(m.get("content", "")).strip()
            content_hash = hashlib.md5(content.encode("utf-8")).hexdigest()
            if content_hash in seen_signatures:
                m["content"] = f"[SYSTEM NOTICE: Duplicate tool execution response pruned (Hash: {content_hash[:8]}...)]"
                pruned_count += 1
            else:
                seen_signatures.add(content_hash)
        sanitized.append(m)
    if prune_older:
        sanitized = list(reversed(sanitized))
    if pruned_count:
        direction = "older" if prune_older else "newer"
        logger.info(f"[Deduplication Guard]: Pruned {pruned_count} {direction} duplicate tool output(s).")
    return sanitized


def compute_stable_hash(msg):
    """Identity hash from original fields only (before truncation / banners)."""
    if msg.get("_proxy_hash"):
        return msg["_proxy_hash"]
    content = str(msg.get("content", ""))
    role = str(msg.get("role", ""))
    extra = str(msg.get("tool_call_id", "") or msg.get("name", "") or "")
    if "tool_calls" in msg:
        extra += str(msg.get("tool_calls"))
    return hashlib.md5(f"{role}:{content}:{extra}".encode("utf-8")).hexdigest()


def stamp_stable_hashes(messages):
    stamped = []
    for m in messages:
        msg = dict(m)
        msg["_proxy_hash"] = compute_stable_hash(msg)
        stamped.append(msg)
    return stamped


def strip_internal_fields(messages):
    cleaned = []
    for m in messages:
        msg = dict(m)
        msg.pop("_proxy_hash", None)
        cleaned.append(msg)
    return cleaned


def get_message_hash(msg):
    return compute_stable_hash(msg)


def first_user_message(messages):
    for m in messages or []:
        if (m.get("role") == "user") and str(m.get("content", "")).strip():
            return m
    return None


def get_chat_root_key(messages, body=None):
    """Stable thread id: client chat id if present, else first user message.

    Returns (key, source) so logs can show why two turns split.
    """
    body = body or {}
    for key in ("chat_id", "conversation_id", "session_id"):
        value = body.get(key)
        if value:
            return f"id:{value}", f"body.{key}"
    nested = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    for key in ("chat_id", "conversation_id", "session_id"):
        value = nested.get(key)
        if value:
            return f"id:{value}", f"metadata.{key}"

    user = first_user_message(messages)
    if not user:
        if not messages:
            return "default_chat", "empty"
        first = messages[0]
        return hashlib.md5(
            f"{first.get('role', '')}:{first.get('content', '')}".encode("utf-8")
        ).hexdigest(), "first-message-hash"
    return hashlib.md5(
        f"user:{user.get('content', '')}".encode("utf-8")
    ).hexdigest(), "first-user-hash"


def _keep_alive_for_pass(is_last_pass):
    ka = normalize_keep_alive(SUMMARY_KEEP_ALIVE)
    if ka is None:
        return None
    if is_last_pass:
        return ka
    if ka in ("0", "0s", "0m"):
        return ka
    return ka


def run_anchored_compaction(
    existing_summary,
    new_messages_to_compact,
    compact_model,
    compact_backend,
    summary_budget_chars,
    is_last_pass=True,
    url_override=None,
    pins=None,
):
    target_tokens = max(500, int(abs(summary_budget_chars) // CHARS_PER_TOKEN))
    logger.info(
        f"[Compactor Pass]: Compacting {len(new_messages_to_compact)} msgs via "
        f"'{compact_model}' on {compact_backend} (Budget: ~{target_tokens} tokens)..."
    )

    system_instruction = (
        "You are an expert Context Compactor for an AI coding agent.\n"
        "Analyze the existing summary state and the new execution history delta provided below.\n"
        f"Update the overall persistent execution state. Target a comprehensive summary size up to {target_tokens} tokens.\n"
        "Output strictly in this structured format:\n\n"
        "### 1. CORE USER INTENT & GOALS\n"
        "- High-level goals, requested features, or target architecture.\n\n"
        "### 2. KEY TECHNICAL FACTS & DISCOVERIES\n"
        "- Verified environment parameters, file paths, dependencies, hardware/model specs, or configs.\n\n"
        "### 3. COMPLETED ACTIONS & DIAGNOSTICS\n"
        "- Summary of code modifications, commands executed, file edits, and diagnostic checks that SUCCEEDED.\n\n"
        "### 4. ABANDONED APPROACHES & FAILURES\n"
        "- Errors encountered, failed build steps, or attempted fixes that FAILED.\n\n"
        "### 5. CURRENT PENDING TASK STATE\n"
        "- What was the exact task in progress immediately prior to the recent context window?\n\n"
    )
    if pins:
        system_instruction += (
            "\nNOTE: The agent has explicitly bookmarked some excerpts as pins. "
            "These are preserved at full fidelity outside this summary and are controlled only by the working model. "
            "Do not re-summarize pin content; you may reference pin ids if relevant. "
            "Do not emit <bookmark> or <unpin> markers.\n"
        )

    user_payload_text = ""
    if existing_summary:
        user_payload_text += f"=== EXISTING SUMMARY STATE ===\n{existing_summary}\n\n"
    if pins:
        pin_ids = ", ".join(p.get("id", "?") for p in pins[:20])
        user_payload_text += f"=== EXISTING PINS (ids only; full text is preserved separately) ===\n{pin_ids}\n\n"
    user_payload_text += "=== NEW CONVERSATION DELTA TO MERGE ===\n"
    for m in new_messages_to_compact:
        role = m.get("role", "user")
        content = strip_think_tags(str(m.get("content", "")))
        # Hard cap so a single tool dump cannot blow the summarizer context
        # even if the outer chunk estimate was optimistic.
        max_tool_in_compact = 1500
        if role == "tool" and len(content) > max_tool_in_compact:
            content = content[:max_tool_in_compact] + "\n...[tool output truncated for compaction pass]..."
        elif len(content) > 8000:
            content = content[:8000] + "\n...[message truncated for compaction pass]..."
        user_payload_text += f"[{role.upper()}]: {content}\n"

    keep_alive = _keep_alive_for_pass(is_last_pass)
    idle_timeout = compact_http_timeout() or 180

    try:
        if compact_backend == "llamaswap":
            if url_override:
                target_endpoint = url_override
                if not target_endpoint.endswith("/chat/completions"):
                    if target_endpoint.endswith("/v1"):
                        target_endpoint = f"{target_endpoint}/chat/completions"
                    else:
                        target_endpoint = f"{target_endpoint}/v1/chat/completions"
            else:
                target_endpoint = llamaswap_chat_url()
            payload = {
                "model": compact_model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_payload_text},
                ],
                "temperature": 0.2,
                "stream": True,
            }
            if keep_alive is not None:
                payload["keep_alive"] = keep_alive
                payload.setdefault("options", {})["keep_alive"] = keep_alive
            status, err_text, content = _post_compact_stream(target_endpoint, payload, idle_timeout)
            if status == 200:
                updated_summary = strip_think_tags((content or "").strip())
                if not updated_summary:
                    logger.error("[Compactor Error via llama-swap]: Empty summary body.")
                    return existing_summary, False
                logger.info("[Compactor Pass via llama-swap]: State updated successfully.")
                return updated_summary, True
            body_snip = (err_text or "")[:2000]
            pretty = body_snip
            try:
                pretty = json.dumps(json.loads(err_text), indent=2, ensure_ascii=False)
                if len(pretty) > 2000:
                    pretty = pretty[:2000] + "\n...[truncated]..."
            except Exception:
                pass
            if status == 404 or "not found" in body_snip.lower():
                _log_block(
                    logging.ERROR,
                    f"[Compactor]: Summary model '{compact_model}' not found on llama-swap (HTTP {status}). Compaction skipped; full history forwarded.",
                    pretty,
                )
            else:
                _log_block(
                    logging.ERROR,
                    f"[Compactor Error via llama-swap]: HTTP {status}",
                    pretty,
                )
            return existing_summary, False

        base = url_override or OLLAMA_URL
        target_endpoint = f"{base}/api/chat"
        payload = {
            "model": compact_model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_payload_text},
            ],
            "stream": True,
            "options": {"temperature": 0.2},
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        status, err_text, content = _post_compact_stream(target_endpoint, payload, idle_timeout)
        if status == 200:
            updated_summary = strip_think_tags((content or "").strip())
            if not updated_summary:
                logger.error("[Compactor Error via Ollama]: Empty summary body.")
                return existing_summary, False
            logger.info("[Compactor Pass via Ollama]: State updated successfully.")
            return updated_summary, True
        body_snip = (err_text or "")[:2000]
        pretty = body_snip
        try:
            pretty = json.dumps(json.loads(err_text), indent=2, ensure_ascii=False)
            if len(pretty) > 2000:
                pretty = pretty[:2000] + "\n...[truncated]..."
        except Exception:
            pass
        if status == 404 or "not found" in body_snip.lower():
            _log_block(
                logging.ERROR,
                f"[Compactor]: Summary model '{compact_model}' not found on Ollama (HTTP {status}). Compaction skipped; full history forwarded.",
                pretty,
            )
        else:
            _log_block(
                logging.ERROR,
                f"[Compactor Error via Ollama]: HTTP {status}",
                pretty,
            )
        return existing_summary, False

    except Exception as e:
        logger.error(
            f"[Compactor Exception]: Request to '{compact_model}' on {compact_backend} failed: {e}. "
            "Compaction skipped; full history will be forwarded."
        )
        return existing_summary, False


def _read_stream_until_done(resp, idle_timeout):
    """Read an SSE or NDJSON stream. Fail only if no bytes arrive for idle_timeout."""
    parts = []
    last = time.time()
    for raw in resp.iter_lines(decode_unicode=True):
        last = time.time()
        if raw is None:
            if time.time() - last > idle_timeout:
                raise TimeoutError(f"no stream data for {idle_timeout}s")
            continue
        line = raw.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            break
        try:
            obj = json.loads(line)
        except Exception:
            continue
        # OpenAI SSE delta
        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or ""
            if not piece and isinstance(choices[0].get("message"), dict):
                piece = choices[0]["message"].get("content") or ""
            if piece:
                parts.append(piece)
            continue
        # Ollama NDJSON
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        piece = msg.get("content") or obj.get("response") or ""
        if piece:
            parts.append(piece)
        if obj.get("done"):
            break
        if time.time() - last > idle_timeout:
            raise TimeoutError(f"no stream data for {idle_timeout}s")
    return "".join(parts)


def _post_compact_stream(url, payload, idle_timeout):
    """POST with stream=True. Idle timeout resets on every chunk; no hard total cap."""
    payload = dict(payload)
    payload["stream"] = True
    # connect timeout 15s, read timeout = idle so a stall fails but a slow
    # generation that keeps emitting does not.
    resp = requests.post(url, json=payload, stream=True, timeout=(15, idle_timeout))
    try:
        if resp.status_code != 200:
            return resp.status_code, resp.text or "", ""
        text = _read_stream_until_done(resp, idle_timeout)
        return 200, "", text
    finally:
        resp.close()


def unload_summary_model(compact_backend, compact_model, url_override=None):
    if not UNLOAD_SUMMARY_AFTER_COMPACT:
        return
    logger.info(f"[Unload]: Releasing summary model '{compact_model}' on {compact_backend}")
    try:
        if compact_backend == "ollama":
            base = url_override or OLLAMA_URL
            requests.post(
                f"{base}/api/generate",
                json={"model": compact_model, "keep_alive": 0, "prompt": "", "stream": False},
                timeout=30,
            )
            return
        roots = []
        if url_override:
            roots.append(url_override)
        roots.append(llamaswap_root())
        roots.append(LLAMASWAP_URL)
        seen = set()
        for root in roots:
            root = _strip_slash(root)
            if not root or root in seen:
                continue
            seen.add(root)
            for url, kwargs in (
                (f"{root}/unload", {"json": {"model": compact_model}}),
                (f"{root}/v1/unload", {"json": {"model": compact_model}}),
                (f"{root}/unload/{compact_model}", {}),
            ):
                try:
                    resp = requests.post(url, timeout=15, **kwargs)
                    if resp.status_code < 500:
                        logger.info(f"[Unload]: llama-swap accepted {url} ({resp.status_code})")
                        return
                except Exception:
                    continue
        logger.warning("[Unload]: No llama-swap unload endpoint accepted the request.")
    except Exception as e:
        logger.warning(f"[Unload]: Failed to unload '{compact_model}': {e}")


def run_chunked_compaction(
    existing_summary,
    overflow_messages,
    compact_model,
    compact_backend,
    summary_budget_chars,
    chunk_limit_chars,
    url_override=None,
    pins=None,
):
    # Bite size is limited by the summarizer context and by CHUNK_RATIO.
    # The actual bite for each pass is further reduced so the full previous
    # summary + next delta still fits (see loop below).
    reserved_ratio = 0.25
    usable_summary_tokens = max(512, int(SUMMARY_CTX_TOKENS * (1.0 - reserved_ratio)))
    summarizer_budget_chars = int(usable_summary_tokens * CHARS_PER_TOKEN)
    effective_chunk_chars = min(chunk_limit_chars, summarizer_budget_chars)
    logger.info(
        f"[Multi-Pass Compactor]: Digesting {len(overflow_messages)} overflow msgs. "
        f"Max bite ~{usable_summary_tokens} tokens "
        f"(SUMMARY_CTX_TOKENS={SUMMARY_CTX_TOKENS}) on {compact_backend}/{compact_model}..."
    )

    # Progressive: each pass receives the full previous summary and emits a
    # replacement. We never truncate the running summary. Instead, the next
    # bite is sized so that (full previous summary + bite + prompt) fits in
    # SUMMARY_CTX_TOKENS. As the summary grows the bites get smaller.
    summarizer_total_chars = int(SUMMARY_CTX_TOKENS * CHARS_PER_TOKEN)
    prompt_overhead_chars = 2000  # system instruction + framing
    logger.info(
        f"[Multi-Pass Compactor]: Progressive passes. "
        f"Each targets full ~{_tok(summary_budget_chars)} tokens. "
        f"Bite shrinks to keep full previous summary + next delta inside summarizer ctx."
    )

    summary = existing_summary
    remaining = list(overflow_messages)
    pass_index = 0
    while remaining:
        pass_index += 1
        summary_len = len(summary or "")
        available = summarizer_total_chars - prompt_overhead_chars - summary_len
        # Still respect the original CHUNK_RATIO / summarizer usable limit
        available = max(800, min(available, effective_chunk_chars))

        chunk = []
        used = 0
        while remaining:
            msg_len = estimate_length(remaining[0])
            if chunk and used + msg_len > available:
                break
            chunk.append(remaining.pop(0))
            used += msg_len
            # Force at least one message even if it alone exceeds available
            if not remaining or used >= available:
                break

        is_last = not remaining
        remaining_chars = sum(estimate_length(m) for m in remaining)
        if is_last or available <= 0:
            est_left = 0
        else:
            est_left = max(1, -(-remaining_chars // available))  # ceil division
        logger.info(
            f"[Multi-Pass Compactor]: Pass {pass_index} "
            f"({len(chunk)} msgs, ~{_tok(used)} tokens, "
            f"summary_in=~{_tok(summary_len)} tokens, budget ~{_tok(summary_budget_chars)} tokens, "
            f"~{est_left} pass(es) left)..."
        )
        summary, ok = run_anchored_compaction(
            summary,
            chunk,
            compact_model,
            compact_backend,
            summary_budget_chars,
            is_last_pass=is_last,
            url_override=url_override,
            pins=pins,
        )
        if not ok:
            if UNLOAD_SUMMARY_AFTER_COMPACT or normalize_keep_alive(SUMMARY_KEEP_ALIVE) in ("0", "0s", "0m"):
                unload_summary_model(compact_backend, compact_model, url_override=url_override)
            return summary, False

    if UNLOAD_SUMMARY_AFTER_COMPACT or normalize_keep_alive(SUMMARY_KEEP_ALIVE) in ("0", "0s", "0m"):
        unload_summary_model(compact_backend, compact_model, url_override=url_override)

    # Budget is a target for the model, not a hard slice. Never cut the
    # progressive summary. If the model overshoots, keep the full output
    # and just warn.
    if summary_budget_chars and summary and len(summary) > summary_budget_chars * 2:
        logger.warning(
            f"[Multi-Pass Compactor]: Summary is ~{_tok(len(summary))} tokens "
            f"(target ~{_tok(summary_budget_chars)}). Keeping full output; no hard cut."
        )

    return summary, True


def snap_active_index(messages, active_idx):
    """
    Prefer a cut on a user turn.
    Never cut between an assistant tool_calls message and its role=tool results.
    If the only user turn is at the very start and using it would leave no overflow,
    fall back to a safe boundary inside the tool-call chain.
    """
    if active_idx <= 0 or active_idx >= len(messages):
        return active_idx

    def safe_tool_boundary(idx):
        """Move left off any tool results so we don't split a call from its outputs."""
        i = idx
        if i < len(messages) and messages[i].get("role") == "tool":
            while i > 0 and messages[i].get("role") == "tool":
                i -= 1
        return i

    i = safe_tool_boundary(active_idx)

    # Prefer the nearest user turn at or before i.
    j = i
    while j > 0 and messages[j].get("role") != "user":
        j -= 1
    if messages[j].get("role") == "user" and j > 0:
        # User turn exists and is not the absolute first message.
        return j

    # Only a user message at index 0 (or none). Using it would make overflow empty.
    # Fall back to the safe tool boundary we already computed so a long tool chain
    # can still be compacted.
    return max(i, 0)


def process_and_tier_messages(messages, body, chat_model=None, chat_backend="llamaswap"):
    req_id = uuid.uuid4().hex[:8]
    try:
        hdr = request.headers.get("x-request-id")
        if hdr:
            req_id = hdr
    except RuntimeError:
        pass

    root_key, key_source = get_chat_root_key(messages, body)
    chat_state = get_or_create_chat_state(root_key)
    latest_summary = chat_state["summary"]
    last_compacted_hash = chat_state["last_anchor"]
    latest_pins = chat_state.get("pins") or []
    frozen_system = chat_state.get("frozen_system")

    logger.info(
        f"[Chat Thread]: req={req_id} key={root_key[:16]}... source={key_source} "
        f"backend={chat_backend} model={chat_model} (PID {os.getpid()})"
    )

    num_ctx, TRIGGER_CHARS, TARGET_ACTIVE_CHARS, SUMMARY_BUDGET_CHARS, CHUNK_LIMIT_CHARS, TOOL_TRUNCATE_LIMIT = calculate_dynamic_thresholds(body)

    # Raw size before any truncation or stripping, so a gap between what the
    # client sent and what we estimate is visible.
    raw_chars = sum(len(str(m.get("content", ""))) for m in messages)
    raw_tool_calls = sum(len(str(m.get("tool_calls", ""))) for m in messages if m.get("tool_calls"))
    logger.info(
        f"[Incoming]: {len(messages)} msgs, raw content {_tok(raw_chars)} tokens "
        f"({raw_chars} chars), tool_calls {_tok(raw_tool_calls)} tokens"
    )

    messages = stamp_stable_hashes(messages)
    if TOOL_OUTPUT_MUTATIONS == "always":
        # Truncation only. Dedupe rewrites already-cached tool messages and
        # invalidates the prefix, so it runs only on the compact path.
        messages = sanitize_tool_outputs(messages, TOOL_TRUNCATE_LIMIT)

    # Pins are applied only at compaction (see compact success path). Scanning
    # and injecting on every turn would change the system prefix mid-cache.
    system_msgs = [m for m in messages if m.get("role") == "system"]
    conversation = [m for m in messages if m.get("role") != "system"]

    if not conversation and not system_msgs:
        return messages

    uncompacted_conversation = conversation
    anchor_from_echo = None
    if system_msgs:
        raw_sys = system_msgs[0].get("content", "")
        cleaned_sys, embedded_anchor = strip_proxy_injections(raw_sys)
        system_msgs[0] = dict(system_msgs[0])
        system_msgs[0]["content"] = cleaned_sys
        if embedded_anchor:
            anchor_from_echo = embedded_anchor
        # Freeze the base system prompt on the first turn. Later turns reuse
        # the stored copy so a client mutation cannot break the prefix.
        if FREEZE_SYSTEM_PROMPT:
            if frozen_system is None:
                frozen_system = cleaned_sys
                update_chat_state(
                    root_key, latest_summary, last_compacted_hash, latest_pins, frozen_system
                )
                logger.info(
                    f"[System Freeze]: locked base system prompt "
                    f"(~{_tok(len(frozen_system))} tokens) for this chat."
                )
            elif cleaned_sys != frozen_system:
                logger.warning(
                    f"[System Freeze]: incoming system differs from frozen copy "
                    f"(in={_tok(len(cleaned_sys))}tok frozen={_tok(len(frozen_system))}tok). "
                    f"Using frozen."
                )
                system_msgs[0]["content"] = frozen_system
            else:
                system_msgs[0]["content"] = frozen_system
    if last_compacted_hash:
        found = False
        for idx in range(len(conversation) - 1, -1, -1):
            if get_message_hash(conversation[idx]) == last_compacted_hash:
                uncompacted_conversation = conversation[idx + 1 :]
                logger.info(
                    f"[Delta Guard]: Stripping {idx + 1} historical messages up to anchor idx {idx} "
                    f"({last_compacted_hash[:8]}...)"
                )
                found = True
                break
        if not found and anchor_from_echo and anchor_from_echo == last_compacted_hash:
            # Client echoed our cleaned payload. The anchor message was stripped
            # from what we returned, so it cannot be in the stream. The incoming
            # conversation is already the post-anchor tail.
            uncompacted_conversation = conversation
            logger.info(
                f"[Delta Guard]: Anchor {last_compacted_hash[:8]}... recovered from echoed "
                f"system marker. Incoming history is the post-compact tail "
                f"({len(conversation)} msgs)."
            )
            found = True
        if not found:
            logger.warning(
                f"[Delta Guard Warning]: Anchor hash {last_compacted_hash[:8]}... not found in conversation stream!"
            )

    summary_len = len(latest_summary)
    pins_len = len(format_pins(latest_pins, 10**9)) if latest_pins else 0
    uncompacted_chars = sum(estimate_length(m) for m in uncompacted_conversation)
    system_chars = sum(estimate_length(m) for m in system_msgs)
    effective_total_chars = summary_len + pins_len + uncompacted_chars + system_chars
    effective_tokens = int(effective_total_chars / CHARS_PER_TOKEN)

    logger.info(
        f"[Context Audit]: Model Ctx: {num_ctx} tokens | Effective Payload: ~{effective_tokens} tokens | "
        f"Float Trigger ({int(TRIGGER_RATIO * 100)}%): ~{_tok(TRIGGER_CHARS)} tokens | "
        f"Active Target ({int(ACTIVE_RATIO * 100)}%): ~{_tok(TARGET_ACTIVE_CHARS)} tokens"
    )

    recent_untouched = [dict(m) for m in uncompacted_conversation]
    if effective_total_chars >= TRIGGER_CHARS:
        logger.info(
            f"[Float Trigger Hit]: Effective footprint (~{_tok(effective_total_chars)} tokens) "
            f"EXCEEDED {int(TRIGGER_RATIO * 100)}% threshold. Compacting..."
        )
        active_budget = TARGET_ACTIVE_CHARS
        active_idx = len(uncompacted_conversation)
        for i in range(len(uncompacted_conversation) - 1, -1, -1):
            msg_len = estimate_length(uncompacted_conversation[i])
            if active_budget - msg_len >= 0:
                active_budget -= msg_len
                active_idx = i
            else:
                break
        active_idx = snap_active_index(uncompacted_conversation, active_idx)
        overflow_delta = uncompacted_conversation[:active_idx]
        recent_untouched = [dict(m) for m in uncompacted_conversation[active_idx:]]

        logger.info(
            f"[Compaction Plan]: overflow={len(overflow_delta)} msgs "
            f"({_tok(sum(estimate_length(m) for m in overflow_delta))} tokens) | "
            f"active={len(recent_untouched)} msgs "
            f"({_tok(sum(estimate_length(m) for m in recent_untouched))} tokens) | "
            f"active_idx={active_idx}"
        )

        # Trigger fired but the active-window walk kept everything.
        # Still compact the older half so we actually call the summarizer.
        if not overflow_delta and len(uncompacted_conversation) > 1:
            force_cut = max(1, len(uncompacted_conversation) // 2)
            force_cut = snap_active_index(uncompacted_conversation, force_cut)
            if force_cut <= 0:
                force_cut = 1
            overflow_delta = uncompacted_conversation[:force_cut]
            recent_untouched = [dict(m) for m in uncompacted_conversation[force_cut:]]
            logger.warning(
                f"[Compaction Plan]: Trigger hit but active window consumed entire "
                f"conversation. Forcing cut at index {force_cut} "
                f"({len(overflow_delta)} overflow / {len(recent_untouched)} active)."
            )

        if overflow_delta:
            compact_backend, compact_model, url_override = resolve_compact_target(chat_backend, chat_model)
            if not compact_model:
                logger.error(
                    "[Compactor]: No usable summary model resolved. "
                    "Skipping compaction; full history forwarded."
                )
                ok = False
                updated_summary = latest_summary
            else:
                logger.info(
                    f"[Delta Compactor]: Digesting {len(overflow_delta)} NEW overflow message(s) "
                    f"via {compact_backend}/{compact_model}"
                )
                compact_src = [dict(m) for m in overflow_delta]
                if TOOL_OUTPUT_MUTATIONS != "never":
                    compact_src = sanitize_tool_outputs(compact_src, TOOL_TRUNCATE_LIMIT)
                    compact_src = deduplicate_tool_outputs(compact_src, prune_older=True)
                updated_summary, ok = run_chunked_compaction(
                    latest_summary,
                    compact_src,
                    compact_model,
                    compact_backend,
                    SUMMARY_BUDGET_CHARS,
                    CHUNK_LIMIT_CHARS,
                    url_override=url_override,
                    pins=latest_pins,
                )
            if ok:
                new_anchor_hash = get_message_hash(overflow_delta[-1])
                # Apply bookmarks/unpins found in the overflow being compacted.
                # Markers in the still-active window stay in the conversation
                # and are applied at the next compaction.
                if PINS_ENABLED:
                    latest_pins, pins_changed = extract_and_apply_markers(overflow_delta, latest_pins)
                    if pins_changed:
                        logger.info(f"[Pins]: applied markers from compacted overflow ({len(latest_pins)} pins)")
                logger.info(f"[Anchor Update]: Set anchor to last overflow msg ({new_anchor_hash[:8]}...)")
                update_chat_state(root_key, updated_summary, new_anchor_hash, latest_pins)
                latest_summary = updated_summary
                last_compacted_hash = new_anchor_hash
                # Prefix is rebuilt by the compact, so collapsing duplicate tool
                # bodies in the new active window is free.
                if TOOL_OUTPUT_MUTATIONS != "never":
                    recent_untouched = sanitize_tool_outputs(recent_untouched, TOOL_TRUNCATE_LIMIT)
                    recent_untouched = deduplicate_tool_outputs(recent_untouched)
                    logger.info(
                        "[Tool Guard]: post-compact active window truncated and deduped."
                    )
            else:
                logger.error(
                    "[Compactor]: Compact failed (model unavailable or error); "
                    "leaving previous anchor in place so history is not stripped. "
                    "Full uncompacted history forwarded."
                )
                recent_untouched = [dict(m) for m in uncompacted_conversation]
    else:
        logger.info("[Context Audit]: Effective footprint within safe boundaries. Bypassing compaction.")

    sys_content = system_msgs[0].get("content", "") if system_msgs else "You are a helpful AI assistant."
    # system_msgs[0] was already stripped of prior injections above.
    structured_system_prompt = sys_content.rstrip()
    if last_compacted_hash:
        structured_system_prompt += f"\n<!-- proxy-anchor:{last_compacted_hash} -->"
    if latest_summary:
        structured_system_prompt += f"{HEADER_SUMMARY}{latest_summary}\n"

    # Inject pins (after summary, before directive)
    if PINS_ENABLED and latest_pins:
        pin_budget = max(500, int(num_ctx * CHARS_PER_TOKEN * PINS_RATIO))
        pin_budget = _cap_tokens(pin_budget, MAX_PINS_TOKENS, "pins")
        pin_text = format_pins(latest_pins, pin_budget)
        if pin_text:
            structured_system_prompt += f"{HEADER_PINS}{pin_text}\n"
            logger.info(f"[Pins]: injected {len(latest_pins)} pin(s) (~{_tok(len(pin_text))} tokens)")

    if INJECT_BOOKMARK_DIRECTIVE and PINS_ENABLED:
        marker = "[SYSTEM DIRECTIVE: BOOKMARK / PIN CAPABILITY]"
        if marker not in structured_system_prompt:
            structured_system_prompt += BOOKMARK_DIRECTIVE
            logger.info("[Pins]: appended bookmark capability directive.")

    if INJECT_SYSTEM_DIRECTIVE:
        directive = SYSTEM_DIRECTIVE or DEFAULT_SYSTEM_DIRECTIVE
        marker = "[SYSTEM DIRECTIVE: ACTIVE EXECUTION RULES"
        if marker not in structured_system_prompt and directive not in structured_system_prompt:
            structured_system_prompt += directive
            logger.info("[Anchor Directive]: Appended system directive to system prompt (KV-stable).")

    if recent_untouched and latest_summary:
        first_active_content = str(recent_untouched[0].get("content", ""))
        first_active_content = strip_active_banner(first_active_content)
        recent_untouched[0]["content"] = f"{HEADER_ACTIVE}\n{first_active_content}"

    has_valid_user = any(
        m.get("role") == "user" and str(m.get("content", "")).strip() != ""
        for m in recent_untouched
    )
    if not has_valid_user:
        last_user_msg = None
        for m in reversed(conversation):
            if m.get("role") == "user":
                last_user_msg = m
                break
        if last_user_msg:
            fallback_user = dict(last_user_msg)
            if not str(fallback_user.get("content", "")).strip():
                fallback_user["content"] = "Continue execution based on current context."
            recent_untouched.insert(0, fallback_user)

    final_payload = [{"role": "system", "content": structured_system_prompt}] + recent_untouched
    # Leave bookmark/unpin markers in the live messages so the model can see
    # them until the next compaction applies them. Only strip from the system
    # prompt copy is unnecessary; markers live in assistant turns.
    final_payload = strip_internal_fields(final_payload)
    final_chars = sum(estimate_length(m) for m in final_payload)
    # Fingerprint the prefix so a cache miss can be matched to a changed message.
    sys_hash = hashlib.md5(structured_system_prompt.encode("utf-8")).hexdigest()[:8]
    prefix_src = "".join(
        f"{m.get('role','')}:{str(m.get('content',''))[:200]}" for m in final_payload[:8]
    )
    prefix_hash = hashlib.md5(prefix_src.encode("utf-8")).hexdigest()[:8]
    logger.info(
        f"[Proxy Complete]: req={req_id} Returning cleaned payload -> ~{_tok(final_chars)} tokens "
        f"across {len(final_payload)} msgs. sys={sys_hash} prefix8={prefix_hash}"
    )
    return final_payload


def extract_payload_specs(body, default_model=None, default_ctx=None):
    if default_ctx is None:
        default_ctx = DEFAULT_MODEL_CTX_TOKENS
    target_model = (
        body.get("base_model_id")
        or (body.get("model_info") or {}).get("base_model_id")
        or (body.get("params") or {}).get("model")
        or body.get("model")
        or default_model
    )
    target_ctx = (
        body.get("num_ctx")
        or (body.get("params") or {}).get("num_ctx")
        or ((body.get("model_info") or {}).get("params") or {}).get("num_ctx")
        or default_ctx
    )
    try:
        target_ctx = int(target_ctx)
    except (ValueError, TypeError):
        target_ctx = default_ctx
    return target_model, target_ctx


def ollama_messages_from_body(body):
    if body.get("messages"):
        return body.get("messages")
    prompt = body.get("prompt")
    if prompt:
        msgs = []
        if body.get("system"):
            msgs.append({"role": "system", "content": body.get("system")})
        msgs.append({"role": "user", "content": prompt})
        return msgs
    return []


def apply_compacted_messages_to_ollama_body(body, cleaned):
    if "messages" in body or body.get("messages") is not None:
        body["messages"] = cleaned
        if cleaned and cleaned[0].get("role") == "system":
            body["system"] = cleaned[0].get("content", "")
        return body
    system = ""
    rest = cleaned
    if cleaned and cleaned[0].get("role") == "system":
        system = cleaned[0].get("content", "")
        rest = cleaned[1:]
    body["system"] = system
    body["prompt"] = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in rest
    )
    return body


def stream_upstream(method, url, **kwargs):
    res = requests.request(method, url, stream=True, timeout=(15, compact_http_timeout() or 900), **kwargs)

    def generate():
        for chunk in res.iter_content(chunk_size=1024):
            if chunk:
                yield chunk

    headers = {k: v for k, v in res.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "connection")}
    return Response(generate(), status=res.status_code, headers=headers)


@app.route("/version", methods=["GET"])
def get_version():
    return jsonify({
        "version": __VERSION__,
        "status": "active",
        "summary_model": SUMMARY_MODEL or "auto",
        "summary_backend": SUMMARY_BACKEND,
        "keep_alive": SUMMARY_KEEP_ALIVE,
        "cache_db": CACHE_DB,
        "inject_directive": INJECT_SYSTEM_DIRECTIVE,
        "pins_enabled": PINS_ENABLED,
        "freeze_system_prompt": FREEZE_SYSTEM_PROMPT,
        "pins_ratio": PINS_RATIO,
        "chars_per_token": CHARS_PER_TOKEN,
        "tool_output_mutations": TOOL_OUTPUT_MUTATIONS,
        "tool_truncate_ratio": TOOL_TRUNCATE_RATIO,
        "max_tool_truncate_tokens": MAX_TOOL_TRUNCATE_TOKENS,
        "max_summary_tokens": MAX_SUMMARY_TOKENS,
        "max_chunk_tokens": MAX_CHUNK_TOKENS,
        "max_active_tokens": MAX_ACTIVE_TOKENS,
        "max_pins_tokens": MAX_PINS_TOKENS,
    })


@app.route("/v1/transform", methods=["POST"])
def openwebui_transform_filter():
    logger.info("---> [OPEN-WEBUI FILTER DETECTED]: POST /v1/transform ---")
    body = request.get_json() or {}
    messages = body.get("messages", [])
    target_model, dynamic_ctx = extract_payload_specs(body, default_model=SUMMARY_MODEL if SUMMARY_MODEL.lower() not in ("", "auto") else None)
    logger.info(
        f"[Payload Scraper]: Workspace '{body.get('id') or body.get('model')}' "
        f"-> Base Model: '{target_model}' | Target Context: {dynamic_ctx} tokens"
    )

    def generate():
        # Space keepalives so the filter's read timeout keeps resetting
        # while a multi-pass compact runs.
        yield b" \n"
        if not messages:
            yield json.dumps({"messages": messages}).encode("utf-8") + b"\n"
            return
        body["num_ctx"] = dynamic_ctx
        done = {"result": None, "error": None}

        def work():
            try:
                done["result"] = process_and_tier_messages(
                    messages, body, chat_model=target_model, chat_backend="llamaswap"
                )
            except Exception as e:
                done["error"] = e

        t = threading.Thread(target=work, daemon=True)
        t.start()
        while t.is_alive():
            t.join(15)
            if t.is_alive():
                yield b" \n"
        if done["error"] is not None:
            logger.error(f"[Transform]: compaction failed: {done['error']}")
            yield json.dumps({"messages": messages, "error": str(done["error"])}).encode("utf-8") + b"\n"
            return
        yield json.dumps({"messages": done["result"]}).encode("utf-8") + b"\n"

    return Response(
        generate(),
        mimetype="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@app.route("/v1/chat/completions", methods=["POST"])
def llama_swap_chat():
    logger.info("--- [Direct Proxy Request]: POST /v1/chat/completions ---")
    body = request.get_json() or {}
    messages = body.get("messages", [])
    model = body.get("model") or request.headers.get("x-model-name") or (None if SUMMARY_MODEL.lower() in ("", "auto") else SUMMARY_MODEL)
    if messages:
        body["messages"] = process_and_tier_messages(
            messages, body, chat_model=model, chat_backend="llamaswap"
        )
    return stream_upstream("POST", llamaswap_chat_url(), json=body)


@app.route("/v1/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
def proxy_llamaswap(path):
    target_url = f"{llamaswap_root()}/v1/{path}"
    if LLAMASWAP_URL.endswith("/v1"):
        target_url = f"{LLAMASWAP_URL}/{path}"
    resp = requests.request(
        method=request.method,
        url=target_url,
        headers={k: v for k, v in request.headers if k.lower() != "host"},
        data=request.get_data(),
        cookies=request.cookies,
        allow_redirects=False,
        timeout=(15, compact_http_timeout() or 900),
    )
    headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "connection")}
    return Response(resp.content, resp.status_code, headers=headers)


@app.route("/api/chat", methods=["POST"])
def ollama_chat():
    logger.info("--- [Ollama Proxy Request]: POST /api/chat ---")
    body = request.get_json() or {}
    messages = ollama_messages_from_body(body)
    model = body.get("model") or (None if SUMMARY_MODEL.lower() in ("", "auto") else SUMMARY_MODEL)
    if messages:
        cleaned = process_and_tier_messages(messages, body, chat_model=model, chat_backend="ollama")
        body = apply_compacted_messages_to_ollama_body(body, cleaned)
    return stream_upstream("POST", f"{OLLAMA_URL}/api/chat", json=body)


@app.route("/api/generate", methods=["POST"])
def ollama_generate():
    logger.info("--- [Ollama Proxy Request]: POST /api/generate ---")
    body = request.get_json() or {}
    messages = ollama_messages_from_body(body)
    model = body.get("model") or (None if SUMMARY_MODEL.lower() in ("", "auto") else SUMMARY_MODEL)
    if messages:
        cleaned = process_and_tier_messages(messages, body, chat_model=model, chat_backend="ollama")
        body = apply_compacted_messages_to_ollama_body(body, cleaned)
    return stream_upstream("POST", f"{OLLAMA_URL}/api/generate", json=body)


@app.route("/api/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
def proxy_ollama(path):
    target_url = f"{OLLAMA_URL}/api/{path}"
    resp = requests.request(
        method=request.method,
        url=target_url,
        headers={k: v for k, v in request.headers if k.lower() != "host"},
        data=request.get_data(),
        cookies=request.cookies,
        allow_redirects=False,
        timeout=(15, compact_http_timeout() or 900),
    )
    headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "connection")}
    return Response(resp.content, resp.status_code, headers=headers)


if __name__ == "__main__":
    app.run(host=PROXY_HOST, port=PROXY_PORT)
