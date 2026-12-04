"""OpenAI-compatible LLM client pointing at the local vLLM server (Qwen2.5-14B-AWQ).

Used for offline extraction (entities, propositions) and the online QA reader.
Provides robust JSON extraction since small models occasionally wrap output in
prose or markdown fences.
"""
from __future__ import annotations

import json
import re
import time


class LLMClient:
    def __init__(self, base_url: str = "http://localhost:8001/v1",
                 model: str = "Qwen/Qwen2.5-14B-Instruct-AWQ",
                 api_key: str = "EMPTY", temperature: float = 0.0,
                 max_tokens: int = 2048, timeout: float = 120.0, retries: int = 3,
                 chat_template_kwargs: dict | None = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        # e.g. {"enable_thinking": False} to disable Qwen3.5 reasoning so output is clean JSON
        self.extra_body = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs else {}

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        last = None
        for attempt in range(self.retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=max_tokens or self.max_tokens,
                    extra_body=self.extra_body,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001 - network/server transients
                last = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after {self.retries} retries: {last}")

    def chat_json(self, messages: list[dict], max_tokens: int | None = None) -> dict | list | None:
        """Call the model and parse a JSON object/array from the reply, or None."""
        txt = self.chat(messages, max_tokens=max_tokens)
        return extract_json(txt)


def extract_json(text: str):
    """Best-effort JSON extraction: fenced block, then first balanced {..}/[..]."""
    if not text:
        return None
    # strip markdown fences
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = [m.group(1)] if m else []
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except Exception:
            pass
        # find first balanced object or array — try whichever bracket appears FIRST
        # (so a leading [...] array parses fully instead of grabbing an inner {})
        brackets = [(o, c) for o, c in (("{", "}"), ("[", "]")) if cand.find(o) != -1]
        brackets.sort(key=lambda oc: cand.find(oc[0]))
        for opener, closer in brackets:
            start = cand.find(opener)
            if start == -1:
                continue
            depth = 0
            for i in range(start, len(cand)):
                if cand[i] == opener:
                    depth += 1
                elif cand[i] == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cand[start:i + 1])
                        except Exception:
                            break
    return None
