"""Provider-agnostic LLM access (OpenAI SDK against any OpenAI-compatible endpoint).

`complete_json` validates the answer with pydantic, retries with the error fed back, logs
every call to `llm_log.jsonl`, enforces the cost limit and optionally caches answers on disk.
It returns None when the step failed; the caller then applies the step's default.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from .. import config
from ..config import Settings
from ..events import EventLog, redact

T = TypeVar("T", bound=BaseModel)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class LLMClient:
    def __init__(self, settings: Settings, run_dir: Path, client: Any = None, events: EventLog | None = None):
        self.s = settings
        self.events = events  # optional EventLog: live llm_start / llm_call / llm_error / warning events
        self._attempt = 0
        self.log_path = Path(run_dir) / "llm_log.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(settings.llm_cache_dir) if settings.llm_cache else None
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=settings.base_url, api_key=settings.api_key or "missing",
                            timeout=config.LLM_TIMEOUT_S, max_retries=2)
        self.client = client
        self.json_mode = True
        self.send_usage = "openrouter.ai" in (settings.base_url or "")
        self.disabled: str | None = None
        self.tokens_in = self.tokens_out = 0
        self.cost = 0.0
        self.per_step: dict[str, dict[str, float]] = {}
        self.notes: list[str] = []

    # ------------------------------------------------------------------ cost
    def _price(self, tin: int, tout: int) -> float:
        return tin * self.s.price_in_per_m / 1e6 + tout * self.s.price_out_per_m / 1e6

    def estimate_cost(self, messages: list[dict[str, str]], out_tokens: int = 1500) -> float:
        tin = sum(len(m["content"]) for m in messages) // 4
        return self._price(tin, out_tokens)

    # ------------------------------------------------------------------ main
    def complete_json(self, step: str, schema: type[T], messages: list[dict[str, str]],
                      validate: Callable[[T], None] | None = None) -> T | None:
        """Ask for JSON matching `schema`. On success the reply is appended to `messages`."""
        if self.disabled:
            self._note(step, f"LLM step failed, defaults used ({self.disabled})")
            return None
        attempt_msgs = list(messages)
        for attempt in range(config.LLM_RETRIES + 1):
            self._attempt = attempt + 1
            if self.s.max_cost_usd is not None:
                est = self.estimate_cost(attempt_msgs)
                if self.cost + est > self.s.max_cost_usd:
                    self._note(step, f"cost limit of ${self.s.max_cost_usd:.2f} would be exceeded "
                                     f"(spent ${self.cost:.4f}, next call ~${est:.4f}); defaults used")
                    return None
            try:
                text = self._call(step, attempt_msgs, schema.__name__)
            except Exception as e:  # noqa: BLE001 - provider errors become a default
                kind = type(e).__name__
                message = redact(str(e), self.s.api_key)
                self._emit("llm_error", step=step, attempt=self._attempt, error=f"{kind}: {message[:300]}")
                if kind in ("AuthenticationError", "PermissionDeniedError", "APIConnectionError",
                            "NotFoundError", "APITimeoutError"):
                    self.disabled = f"{kind}: {message[:120]}"
                self._note(step, f"LLM step failed, defaults used ({kind}: {message[:120]})")
                return None
            try:
                obj = schema.model_validate_json(_strip(text))
                if validate:
                    validate(obj)
                messages.append({"role": "assistant", "content": text})
                return obj
            except (ValidationError, ValueError) as e:
                err = str(e)[:800]
                attempt_msgs = attempt_msgs + [
                    {"role": "assistant", "content": text[:4000]},
                    {"role": "user", "content": f"Your answer was invalid: {err}\n"
                                                "Reply again with corrected JSON only."}]
        self._note(step, "LLM step failed, defaults used (invalid answers after retries)")
        return None

    def _call(self, step: str, messages: list[dict[str, str]], schema_name: str = "") -> str:
        key = None
        if self.cache_dir:
            key = hashlib.sha256(json.dumps([self.s.model, messages, schema_name], sort_keys=True).encode()).hexdigest()
            hit = self.cache_dir / f"{key}.json"
            if hit.exists():
                data = json.loads(hit.read_text())
                self._ledger(step, messages, data["text"], 0, 0, 0.0, 0.0, cached=True)
                return data["text"]
        self._emit("llm_start", step=step, attempt=self._attempt, n_messages=len(messages), model=self.s.model)
        t0 = time.time()
        kw: dict[str, Any] = {"model": self.s.model, "messages": messages, "temperature": 0,
                              "max_tokens": self.s.llm_max_tokens}
        if self.send_usage:  # OpenRouter-only fields; other providers may reject them with a 400
            extra: dict[str, Any] = {"usage": {"include": True}}  # reports the real cost
            if self.s.llm_reasoning_effort:
                extra["reasoning"] = {"effort": self.s.llm_reasoning_effort}
            kw["extra_body"] = extra
        if self.json_mode:
            kw["response_format"] = {"type": "json_object"}
        while True:
            try:
                resp = self.client.chat.completions.create(**kw)
                break
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ not in ("BadRequestError", "UnprocessableEntityError"):
                    raise
                # the provider rejected an optional field: drop it for this and all later calls
                if "extra_body" in kw:
                    kw.pop("extra_body")
                    self.send_usage = False
                elif "response_format" in kw:
                    kw.pop("response_format")
                    self.json_mode = False
                else:
                    raise
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        tin = int(getattr(u, "prompt_tokens", 0) or 0)
        tout = int(getattr(u, "completion_tokens", 0) or 0)
        cost = getattr(u, "cost", None)
        if cost is None and u is not None and getattr(u, "model_extra", None):
            cost = u.model_extra.get("cost")
        cost = float(cost) if cost is not None else self._price(tin, tout)
        self.tokens_in += tin
        self.tokens_out += tout
        self.cost += cost
        st = self.per_step.setdefault(step, {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "calls": 0,
                                             "latency_s": 0.0})
        lat = time.time() - t0
        st["tokens_in"] += tin
        st["tokens_out"] += tout
        st["cost_usd"] += cost
        st["calls"] += 1
        st["latency_s"] += lat
        self._ledger(step, messages, text, tin, tout, lat, cost)
        if key and self.cache_dir and redact(text, self.s.api_key) == text:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps({"text": text}))
        return text

    def _ledger(self, step: str, messages: list[dict[str, str]], text: str, tin: int, tout: int,
                lat: float, cost: float, cached: bool = False) -> None:
        rec = {"step": step, "prompt": redact(messages[-1]["content"], self.s.api_key), "n_messages": len(messages),
               "response": redact(text, self.s.api_key), "tokens_in": tin, "tokens_out": tout, "latency_s": round(lat, 3),
               "cost_usd": round(cost, 6), "cached": cached, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._emit("llm_call", step=step, attempt=self._attempt, model=self.s.model, prompt=rec["prompt"],
                   response=rec["response"], tokens_in=tin, tokens_out=tout, cost_usd=rec["cost_usd"],
                   latency_s=rec["latency_s"], cached=cached,
                   totals={"tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                           "cost_usd": round(self.cost, 6)})

    def _emit(self, type_: str, **data: Any) -> None:
        if self.events is not None:
            self.events.emit(type_, **data)

    def _note(self, step: str, msg: str) -> None:
        msg = redact(msg, self.s.api_key)
        self.notes.append(f"{step}: {msg}")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "note": msg}) + "\n")
        self._emit("warning", step=step, message=msg)


def _strip(text: str) -> str:
    t = FENCE.sub("", text.strip()).strip()
    if not t.startswith("{"):
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            t = t[a: b + 1]
    return t
