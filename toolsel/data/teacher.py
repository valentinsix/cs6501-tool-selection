"""Open-weight teacher served in-process with vLLM (offline batch inference)."""

from __future__ import annotations

import json
from typing import Any

from toolsel.format import ParseError, parse_tool_calls, render_prompt


def _json_sampling_params(schema: dict, **kw):
    from vllm import SamplingParams
    try:  # vLLM >= 0.11
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema), **kw)
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(guided_decoding=GuidedDecodingParams(json=schema), **kw)


class Teacher:
    def __init__(self, model: str, max_model_len: int = 8192, gpu_memory_utilization: float = 0.9,
                 seed: int = 0, **llm_kwargs):
        from vllm import LLM
        self.model = model
        self.llm = LLM(model=model, max_model_len=max_model_len, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": 0, "video": 0}, **llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def _chat_prompt(self, user: str, system: str | None, thinking: bool) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)

    def generate_json(self, prompts: list[str], schemas: list[dict] | dict, system: str | None = None,
                      temperature: float = 0.8, top_p: float = 0.95, max_tokens: int = 2048,
                      seed: int | None = None) -> list[Any | None]:
        """One JSON object per prompt, constrained to its schema (None if unparseable)."""
        if isinstance(schemas, dict):
            schemas = [schemas] * len(prompts)
        texts = [self._chat_prompt(p, system, thinking=False) for p in prompts]
        params = [_json_sampling_params(s, temperature=temperature, top_p=top_p,
                                        max_tokens=max_tokens,
                                        seed=None if seed is None else seed + i)
                  for i, s in enumerate(schemas)]
        outs = self.llm.generate(texts, params)
        results = []
        for o in outs:
            try:
                results.append(json.loads(o.outputs[0].text))
            except (json.JSONDecodeError, IndexError):
                results.append(None)
        return results

    def solve(self, queries: list[str], toolsets: list[list[dict]], thinking: bool = False,
              max_tokens: int = 1024) -> list[list[dict] | None]:
        """Answer tool-selection prompts in the exact training/eval format (see toolsel.format).
        Per query: list of calls ([] = plain-text answer), or None if a tool call was malformed."""
        from vllm import SamplingParams
        texts = [render_prompt(self.tokenizer, q, t) for q, t in zip(queries, toolsets)]
        if thinking:  # render_prompt disables thinking; reopen the think block instead
            texts = [t.removesuffix("<think>\n\n</think>\n\n") + "<think>\n" for t in texts]
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens + (4096 if thinking else 0))
        outs = self.llm.generate(texts, sp)
        results = []
        for o, tools in zip(outs, toolsets):
            text = o.outputs[0].text
            try:
                results.append(parse_tool_calls(text, tools))
            except ParseError:
                results.append(None if "<tool_call>" in text else [])
        return results
