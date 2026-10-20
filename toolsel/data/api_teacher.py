"""Teacher served through OpenRouter (OpenAI-compatible API), same interface as Teacher.

Key: OPENROUTER_API_KEY (slurm/env.sh sources ~/.openrouter_env). Spending is tracked from the
cost OpenRouter reports per request; `BudgetExceeded` stops the stage at `max_cost_usd`.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor


TYPE_TO_JSONSCHEMA = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


class BudgetExceeded(RuntimeError):
    pass


def _to_openai_params(spec: dict) -> dict:
    spec = copy.deepcopy(spec)
    t = spec.get("type")
    if t in TYPE_TO_JSONSCHEMA:
        spec["type"] = TYPE_TO_JSONSCHEMA[t]
    for key in ("properties",):
        if key in spec:
            spec[key] = {k: _to_openai_params(v) for k, v in spec[key].items()}
    if "items" in spec:
        spec["items"] = _to_openai_params(spec["items"])
    spec.pop("optional", None)
    return spec


def to_openai_tools(tools: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """BFCL docs -> OpenAI tools; returns (tools, api_name -> original name)."""
    out, back = [], {}
    for t in tools:
        api_name = re.sub(r"[^a-zA-Z0-9_-]", "_", t["name"])[:64]
        back[api_name] = t["name"]
        out.append({"type": "function", "function": {
            "name": api_name, "description": t["description"],
            "parameters": _to_openai_params(t["parameters"])}})
    return out, back


class OpenRouterTeacher:
    def __init__(self, model: str, max_cost_usd: float, concurrency: int = 32,
                 base_url: str = "https://openrouter.ai/api/v1", max_retries: int = 4):
        from openai import OpenAI
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set (see ~/.openrouter_env)")
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=key, max_retries=max_retries, timeout=120)
        self.max_cost, self.concurrency = max_cost_usd, concurrency
        self.cost, self.calls, self.failures = 0.0, 0, 0
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- plumbing

    def _request(self, **kw):
        with self.lock:
            if self.cost >= self.max_cost:
                raise BudgetExceeded(f"spent ${self.cost:.3f} >= cap ${self.max_cost}")
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                extra_body={"usage": {"include": True}, "provider": {"require_parameters": True}},
                **kw)
        except Exception as e:  # network / provider error after retries: drop this item
            with self.lock:
                self.failures += 1
            print(f"[openrouter] request failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return None
        cost = getattr(resp.usage, "cost", None) or (resp.usage.model_extra or {}).get("cost", 0.0)
        with self.lock:
            self.cost += float(cost or 0.0)
            self.calls += 1
        return resp

    def _map(self, fn, items):
        t0 = time.time()
        with ThreadPoolExecutor(self.concurrency) as ex:
            results = list(ex.map(fn, items))
        print(f"[openrouter] {self.model}: {len(items)} requests in {time.time() - t0:.0f}s, "
              f"total ${self.cost:.3f} over {self.calls} calls, {self.failures} failures", flush=True)
        return results

    def stats(self) -> dict:
        return {"model": self.model, "cost_usd": round(self.cost, 4), "calls": self.calls,
                "failures": self.failures}

    # ---------------------------------------------------------------- interface

    def generate_json(self, prompts, schemas, system=None, temperature=0.8, top_p=0.95,
                      max_tokens=2048, seed=None):
        if isinstance(schemas, dict):
            schemas = [schemas] * len(prompts)

        def one(args):
            i, (prompt, schema) = args
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
            resp = self._request(
                messages=msgs, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                seed=None if seed is None else seed + i,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "output", "strict": True, "schema": schema}})
            try:
                return json.loads(resp.choices[0].message.content)
            except Exception:
                return None
        return self._map(one, list(enumerate(zip(prompts, schemas))))

    def solve(self, queries, toolsets, thinking=False, max_tokens=1024):
        """Blind solve with the API's native tool calling (independent of our prompt format).
        Per query: list of calls ([] = answered without a call), or None if the request failed."""
        def one(args):
            query, tools = args
            api_tools, back = to_openai_tools(tools)
            resp = self._request(messages=[{"role": "user", "content": query}], tools=api_tools,
                                 tool_choice="auto", temperature=0.0, max_tokens=max_tokens)
            if resp is None:
                return None
            calls = []
            for tc in resp.choices[0].message.tool_calls or []:
                try:
                    calls.append({"name": back.get(tc.function.name, tc.function.name),
                                  "arguments": json.loads(tc.function.arguments or "{}")})
                except json.JSONDecodeError:
                    return None
            return calls
        return self._map(one, list(zip(queries, toolsets)))
