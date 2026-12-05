"""LLM clients (standard library only).

Provider is selected with environment variables:
  AISQA_LLM_PROVIDER = openai | anthropic | mock
  AISQA_LLM_MODEL    = model name (pin the exact version for the paper)
  AISQA_LLM_BASE_URL = optional, for OpenAI-compatible servers (vLLM, Ollama, Azure proxy)
  OPENAI_API_KEY / ANTHROPIC_API_KEY
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request


class LLMClient:
    def __init__(self, model: str, temperature: float = 0.0, seed: int | None = None):
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def complete(self, system: str, prompt: str) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


MAX_TOKENS = int(os.environ.get("AISQA_LLM_MAX_TOKENS", "4096"))
# per-request timeout; raise it when several runs share one local server (requests queue)
TIMEOUT_S = float(os.environ.get("AISQA_LLM_TIMEOUT", "300"))


def _post(url: str, headers: dict, body: dict, retries: int = 5) -> dict:
    data = json.dumps(body).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return json.loads(r.read().decode())
        except Exception:  # network/rate limit: exponential back-off
            if i == retries - 1:
                raise
            time.sleep(2 ** i + random.random())
    raise RuntimeError("unreachable")


class OpenAIClient(LLMClient):
    def complete(self, system: str, prompt: str) -> str:
        base = os.environ.get("AISQA_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        # output cap = the AnthropicClient's; without it a local server with context shifting
        # (Ollama/llama.cpp) can generate forever on a degenerate repetition loop
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}]}
        if self.seed is not None:
            body["seed"] = self.seed
        res = _post(f"{base}/chat/completions",
                    {"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}, body)
        self.calls += 1
        u = res.get("usage", {})
        self.prompt_tokens += u.get("prompt_tokens", 0)
        self.completion_tokens += u.get("completion_tokens", 0)
        return res["choices"][0]["message"]["content"]


class AnthropicClient(LLMClient):
    def complete(self, system: str, prompt: str) -> str:
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "temperature": self.temperature,
                "system": system, "messages": [{"role": "user", "content": prompt}]}
        res = _post("https://api.anthropic.com/v1/messages",
                    {"Content-Type": "application/json",
                     "x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""),
                     "anthropic-version": "2023-06-01"}, body)
        self.calls += 1
        u = res.get("usage", {})
        self.prompt_tokens += u.get("input_tokens", 0)
        self.completion_tokens += u.get("output_tokens", 0)
        return "".join(b.get("text", "") for b in res["content"])


class MockLLM(LLMClient):
    """Deterministic stand-in used ONLY for smoke tests of the pipeline.

    It emits a pseudo-test whose header encodes whether execution feedback
    was present in the prompt, so the simulated runner can react to it.
    Its output has no scientific meaning.
    """

    def complete(self, system: str, prompt: str) -> str:
        self.calls += 1
        self.prompt_tokens += len(prompt) // 4
        target = re.search(r"TARGET_ID: (\S+)", prompt)
        fb = "EXECUTION FEEDBACK" in prompt and "none" not in prompt.split("EXECUTION FEEDBACK", 1)[1][:40]
        kind = "patch" if "Fix the test" in prompt else "new"
        code = (f"// mock-test target={target.group(1) if target else '?'} "
                f"feedback={int(fb)} kind={kind}\n@Test public void testGenerated() {{ }}")
        self.completion_tokens += len(code) // 4
        return f"```java\n{code}\n```"


def make_llm(provider: str | None = None, model: str | None = None,
             temperature: float = 0.0, seed: int | None = None) -> LLMClient:
    provider = (provider or os.environ.get("AISQA_LLM_PROVIDER", "mock")).lower()
    model = model or os.environ.get("AISQA_LLM_MODEL", "mock")
    cls = {"openai": OpenAIClient, "anthropic": AnthropicClient, "mock": MockLLM}[provider]
    return cls(model=model, temperature=temperature, seed=seed)


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:java)?\s*\n(.*?)```", text, re.S)
    return (m[-1] if m else text).strip()
