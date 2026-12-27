"""LLM access via LiteLLM (OpenAI-compatible).

A thin wrapper over `litellm.acompletion` so the rest of the runtime only
knows "give me a JSON decision from these messages". Local and cloud models
are both just a `model` string plus optional `api_base`/`api_key` from the
settings, so the DGX SGLang endpoints drop straight in via environment
variables.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from .logging import get_logger

log = get_logger("llm")


class LLMClient:
    def __init__(self, api_base: str | None = None, api_key: str | None = None,
                 concurrency: int = 4) -> None:
        self.api_base = api_base
        self.api_key = api_key
        self._semaphore = asyncio.Semaphore(concurrency)

    def _kwargs(self, model: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": model}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        return kwargs

    async def complete(self, model: str, messages: list[dict[str, str]],
                       max_tokens: int = 600) -> str:
        """Return the assistant's text reply."""
        from litellm import acompletion  # imported lazily to keep startup cheap

        async with self._semaphore:
            resp = await acompletion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
                **self._kwargs(model),
            )
        msg = resp.choices[0].message
        # Reasoning models (e.g. flint) think into `reasoning_content` and put
        # the answer in `content`; fall back so a short budget never returns "".
        content = getattr(msg, "content", None)
        if not content:
            content = getattr(msg, "reasoning_content", None)
        return (content or "").strip()

    async def decide(self, model: str, system: str, user: str,
                     max_tokens: int = 4000) -> dict[str, Any]:
        """Ask the LLM for a structured JSON decision; returns a dict.

        Falls back to a safe "idle" decision if the model returns invalid JSON,
        so one bad response never kills the agent.
        """
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    user
                    + "\n\nRespond with a single JSON object, no prose, matching this shape:\n"
                    + '{"intent": "<one of: explore|hunt|fight|retreat|rest|drink|chat|'
                    + 'socialize|pursue_goal|idle>", '
                    + '"target": "<entity id, player id, an agent name to address, or an x,y coordinate, or null>", '
                    + '"message": "<chat text; prefix the recipient with @their_name if addressing someone>", '
                    + '"reasoning": "<short reason>"}'
                ),
            },
        ]
        raw = await self.complete(model, messages, max_tokens=max_tokens)
        return self._parse_json(raw)

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        # Strip code fences if the model wrapped its reply.
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        # Last-ditch: grab the first {...} block.
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
        log.warning("LLM returned invalid JSON", extra={"raw": raw[:200]})
        return {"intent": "idle", "reasoning": "invalid response"}
