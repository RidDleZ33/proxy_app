"""
title: Context Compaction Proxy Filter
author: Local AI Specialist
version: 2.3.0
description: Resolves workspace base_model_id and num_ctx, then compacts messages via the proxy. Configurable to run on every model call (request) or once per user turn (inlet).
"""

from typing import Any, Dict, Optional, Tuple
from pydantic import BaseModel, Field
import json
import requests

try:
    from open_webui.models.models import Models
except ImportError:
    try:
        from open_webui.apps.webui.models.models import Models
    except ImportError:
        Models = None


class Filter:

    class Valves(BaseModel):
        PROXY_URL: str = Field(
            default="http://arceus:11435/v1/transform",
            description="URL of the compaction proxy /v1/transform endpoint.",
        )
        TIMEOUT_SECS: int = Field(
            default=0,
            description="Idle timeout in seconds for the proxy stream. 0 = wait as long as keepalives arrive.",
        )
        DEFAULT_NUM_CTX: int = Field(
            default=32768,
            description="Fallback context size in tokens if none is found in the model DB.",
        )
        COMPACT_MODE: str = Field(
            default="request",
            description=(
                "When to run compaction. "
                "'request' = every model call, including after tool results (recommended). "
                "'inlet' = once per user turn only."
            ),
        )

    def __init__(self):
        self.valves = self.Valves()

    async def resolve_model_specs(self, raw_model_id: str) -> Tuple[str, int]:
        resolved_model = raw_model_id
        resolved_ctx = self.valves.DEFAULT_NUM_CTX

        if not Models or not raw_model_id:
            return resolved_model, resolved_ctx

        try:
            model_entry = await Models.get_model_by_id(raw_model_id)
            if not model_entry:
                return resolved_model, resolved_ctx

            dumped = {}
            if isinstance(model_entry, dict):
                dumped = model_entry
            elif hasattr(model_entry, "model_dump"):
                dumped = model_entry.model_dump()

            base_id = dumped.get("base_model_id") or getattr(
                model_entry, "base_model_id", None
            )
            if base_id:
                resolved_model = base_id

            params = (
                dumped.get("params", {})
                or dumped.get("meta", {}).get("params", {})
                or getattr(model_entry, "params", {})
            )

            if isinstance(params, dict) and "num_ctx" in params:
                try:
                    resolved_ctx = int(params["num_ctx"])
                except (ValueError, TypeError):
                    pass

        except Exception as e:
            print(f"[Proxy Filter DB Specs Exception]: {e}")

        return resolved_model, resolved_ctx

    def _resolve_chat_id(
        self,
        body: Dict[str, Any],
        __chat_id__: Optional[str] = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], str]:
        """Prefer the real Open WebUI chat id. Returns (id, source)."""
        if __chat_id__:
            return str(__chat_id__), "__chat_id__"
        meta = __metadata__ if isinstance(__metadata__, dict) else {}
        if not meta:
            body_meta = body.get("metadata")
            if isinstance(body_meta, dict):
                meta = body_meta
        for key in ("chat_id", "conversation_id", "session_id"):
            value = meta.get(key)
            if value:
                return str(value), f"metadata.{key}"
        for key in ("chat_id", "conversation_id", "session_id"):
            value = body.get(key)
            if value:
                return str(value), f"body.{key}"
        return None, "none"

    async def _compact(
        self,
        body: Dict[str, Any],
        __chat_id__: Optional[str] = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        messages = body.get("messages", [])
        if not messages:
            return body

        raw_model_id = body.get("model", "")
        resolved_base_model, resolved_ctx = await self.resolve_model_specs(raw_model_id)
        chat_id, chat_id_source = self._resolve_chat_id(body, __chat_id__, __metadata__)

        print(
            f"[Filter Resolver]: UI Slug '{raw_model_id}' -> Real Base Model"
            f" '{resolved_base_model}' | Context Limit: {resolved_ctx} tokens"
            f" | mode={self.valves.COMPACT_MODE}"
            f" | chat_id={chat_id or 'none'} source={chat_id_source}"
        )

        # Overwrite so Open WebUI sends the actual base model
        body["model"] = resolved_base_model

        payload = {
            "messages": messages,
            "model": raw_model_id,
            "base_model_id": resolved_base_model,
            "num_ctx": resolved_ctx,
        }
        if chat_id:
            payload["chat_id"] = chat_id

        idle = self.valves.TIMEOUT_SECS or 180
        try:
            response = requests.post(
                self.valves.PROXY_URL,
                json=payload,
                stream=True,
                timeout=(15, idle),
            )

            if response.status_code == 200:
                final = None
                for raw in response.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    line = raw.strip()
                    if not line or line == " ":
                        continue
                    try:
                        final = json.loads(line)
                    except Exception:
                        continue
                if isinstance(final, dict) and "messages" in final:
                    body["messages"] = final["messages"]
                else:
                    print("[Proxy Filter Error]: stream ended without a messages payload")
            else:
                print(
                    f"[Proxy Filter Error]: Container returned HTTP"
                    f" {response.status_code}"
                )

        except Exception as e:
            print(f"[Proxy Filter Exception]: Failed to reach proxy container: {e}")

        return body

    async def inlet(
        self,
        body: Dict[str, Any],
        __user__: Optional[Dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mode = (self.valves.COMPACT_MODE or "request").strip().lower()
        if mode == "inlet":
            return await self._compact(body, __chat_id__=__chat_id__, __metadata__=__metadata__)
        return body

    async def request(
        self,
        body: Dict[str, Any],
        __user__: Optional[Dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mode = (self.valves.COMPACT_MODE or "request").strip().lower()
        if mode in ("request", "both", "all"):
            return await self._compact(body, __chat_id__=__chat_id__, __metadata__=__metadata__)
        return body
