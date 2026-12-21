# -*- coding: utf-8 -*-
"""Unified LLM client for EvoWiki (Wiki Builder, QA Reader and LLM-as-judge).

EvoWiki talks to any OpenAI-compatible `/chat/completions` endpoint: a public
API, a local vLLM / Ollama / SGLang server, or a gateway. Nothing is
hard-coded. Every model is described by an entry in MODEL_REGISTRY, and
credentials are read from environment variables.

Quick start (no code edits needed). The three preset keys below are enabled
automatically as soon as their environment variables are set, e.g.::

    export EVOWIKI_DEEPSEEK_API_MODEL=your_deepseek_model_name
    export EVOWIKI_DEEPSEEK_BASE_URL=your_openai_compatible_base_url
    export EVOWIKI_DEEPSEEK_API_KEY=your_api_key
    python run/build_wiki.py --dataset CrossMeet-ZH     # default Builder: deepseek-v4

The preset keys (`deepseek-v4`, `qwen3.5-397b-a17b`, `gemini-3.1-pro`) are the
aliases used in the paper; they are NOT tied to any vendor. Point them at any
model you like, or register additional keys with register_model() and pass them
via --model / --build-model / --judge-model.

Design notes:
  - One `chat(model_key, messages, ...)` entry for every component.
  - Reasoning models emit <think>...</think>; we strip it by default.
  - Robust retries; raise after exhausting retries so the runner can record the
    failure and (with resume) retry only the failed items later.
"""
import os
import re
import sys
import time
import threading
import requests


# Stream per-attempt retry diagnostics to stderr. Off by default so QA runs stay
# quiet. Set the environment variable
# LLM_RETRY_VERBOSE=1, to watch failed Builder calls being retried.
RETRY_VERBOSE = os.environ.get("LLM_RETRY_VERBOSE", "") not in ("", "0", "false", "False")

# Per-request read timeout (seconds). Very long contexts can take a while to
# read + generate; raise it with LLM_TIMEOUT=<seconds> without code edits.
DEFAULT_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "600"))


# ============================================================
# Global usage accounting (thread-local)
# ------------------------------------------------------------
# Building a Wiki issues one call per meeting, and a caller that only reads the
# return value of the LAST call would miss every earlier call's token cost.
# Bracket any sequence of chat()/simple_chat() calls with usage_track_start() /
# usage_track_stop() to get the true end-to-end token total for that sequence.
# Thread-local so concurrent build workers do not cross-contaminate totals.
# ============================================================
_usage_tls = threading.local()


def usage_track_start():
    """Begin accumulating usage on the CURRENT thread. Returns nothing;
    call usage_track_stop() to retrieve the accumulated totals."""
    _usage_tls.acc = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                      "n_calls": 0}


def usage_track_stop():
    """Stop accumulating and return the totals accrued since the matching
    usage_track_start() on this thread (as a plain dict)."""
    acc = getattr(_usage_tls, "acc", None)
    _usage_tls.acc = None
    return acc or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                   "n_calls": 0}


def _usage_track_record(usage):
    acc = getattr(_usage_tls, "acc", None)
    if acc is None:
        return
    usage = usage or {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        acc[k] = acc.get(k, 0) + int(usage.get(k, 0) or 0)
    acc["n_calls"] = acc.get("n_calls", 0) + 1


def _retry_log(model_key, attempt, retries, err, wait):
    if not RETRY_VERBOSE:
        return
    if attempt + 1 < retries:
        tail = f"; retry {attempt + 2}/{retries} in {wait:.1f}s"
    else:
        tail = "; no retries left -> raising"
    print(f"    [llm_api][retry] {model_key} attempt {attempt + 1}/{retries} "
          f"failed: {str(err)[:180]}{tail}", file=sys.stderr, flush=True)


# ============================================================
# Model registry
#   key -> {
#     "api_model":      model name sent to the endpoint,
#     "base_url":       OpenAI-compatible base, e.g. "https://api.openai.com/v1"
#                       (a full ".../chat/completions" URL is also accepted),
#     "api_key":        bearer token (optional for local servers),
#     "extra_headers":  optional dict merged into the request headers,
#     "enabled":        when False the runners skip this model,
#     "is_reasoning":   strip <think>...</think> from the output,
#     "ctx_tokens":     context window, used to budget the reader prompt,
#     "thinking_toggle": send chat_template_kwargs.enable_thinking=False
#                       (understood by vLLM-style servers) to save tokens,
#   }
# ============================================================

# preset key -> (API_MODEL env, BASE_URL env, API_KEY env, ctx_tokens,
#                is_reasoning, thinking_toggle)
_PRESETS = {
    # Builder (default) and Reader
    "deepseek-v4":       ("EVOWIKI_DEEPSEEK_API_MODEL", "EVOWIKI_DEEPSEEK_BASE_URL",
                         "EVOWIKI_DEEPSEEK_API_KEY", 1048576, True, False),
    # Reader
    "qwen3.5-397b-a17b": ("EVOWIKI_QWEN_API_MODEL", "EVOWIKI_QWEN_BASE_URL",
                         "EVOWIKI_QWEN_API_KEY", 262144, True, True),
    # LLM-as-judge (its context size is never budgeted, judging uses short prompts)
    "gemini-3.1-pro":    ("EVOWIKI_GEMINI_API_MODEL", "EVOWIKI_GEMINI_BASE_URL",
                         "EVOWIKI_GEMINI_API_KEY", 1048576, False, False),
}


MODEL_REGISTRY = {}


def register_model(key: str, api_model: str, base_url: str = None, api_key: str = None,
                   extra_headers: dict = None, enabled: bool = True,
                   is_reasoning: bool = False, ctx_tokens: int = 32768,
                   thinking_toggle: bool = False) -> None:
    """Add (or replace) a model under `key` in MODEL_REGISTRY."""
    MODEL_REGISTRY[key] = {
        "api_model": api_model,
        "base_url": base_url,
        "api_key": api_key,
        "extra_headers": extra_headers or {},
        "enabled": bool(enabled),
        "is_reasoning": bool(is_reasoning),
        "ctx_tokens": ctx_tokens,
        "thinking_toggle": bool(thinking_toggle),
    }


def _build_registry() -> dict:
    """Register the preset keys; a preset is enabled iff its API-model and
    base-URL environment variables are both set."""
    for key, (m_env, u_env, k_env, ctx, reasoning, toggle) in _PRESETS.items():
        api_model, base_url = os.environ.get(m_env), os.environ.get(u_env)
        register_model(key, api_model, base_url, os.environ.get(k_env),
                       enabled=bool(api_model and base_url),
                       is_reasoning=reasoning, ctx_tokens=ctx, thinking_toggle=toggle)
        MODEL_REGISTRY[key]["env"] = (m_env, u_env, k_env)
    return MODEL_REGISTRY


MODEL_REGISTRY = _build_registry()


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    """Raised when an LLM call fails after all retries."""


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (and a dangling unclosed <think>)."""
    if not text:
        return text
    text = _THINK_RE.sub("", text)
    # handle truncated reasoning where </think> was never emitted
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>")[0]
    return text.strip()


def resolve_model(model_key: str) -> dict:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"unknown model_key '{model_key}'. "
                       f"Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_key]


def is_enabled(model_key: str) -> bool:
    return MODEL_REGISTRY.get(model_key, {}).get("enabled", False)


def enabled_models() -> list:
    return [k for k, v in MODEL_REGISTRY.items() if v.get("enabled")]


def model_ctx_tokens(model_key: str, default: int = 32768) -> int:
    """Context budget used for the local estimate before submitting a prompt."""
    return MODEL_REGISTRY.get(model_key, {}).get("ctx_tokens") or default


def estimate_tokens(text: str) -> int:
    """Conservative token estimate without a tokenizer dependency.

    A heuristic only. Actual token counts depend on the endpoint tokenizer.
    """
    if not text:
        return 0
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return int(cjk * 1.05 + (len(text) - cjk) * 0.35) + 1


def _chat_url(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


# ============================================================
# Backend caller
# ============================================================
def _call_openai_compatible(cfg, messages, max_tokens, temperature, timeout,
                            enable_thinking=False):
    payload = {
        "model": cfg["api_model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    # vLLM-style servers accept this toggle to skip the reasoning phase, so the
    # token budget is spent on the answer itself. Only sent when the model entry
    # opts in (thinking_toggle=True), since strict endpoints may reject it.
    if cfg.get("thinking_toggle") and not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    headers.update(cfg.get("extra_headers") or {})
    resp = requests.post(_chat_url(cfg.get("base_url")), headers=headers,
                         json=payload, timeout=timeout)
    # Provider responses may echo credentials or prompts. Do not persist those.
    if resp.status_code != 200:
        raise LLMError(f"http_{resp.status_code}")
    try:
        j = resp.json()
    except Exception:
        raise LLMError("bad_json")
    if not isinstance(j, dict) or not j.get("choices"):
        # gateway returned 200 but no completion (e.g. {"error": ...} on overload)
        raise LLMError("no_choices")
    if j["choices"][0].get("finish_reason") in {"length", "content_filter"}:
        raise LLMError("Incomplete model response")
    content = j["choices"][0]["message"]["content"]
    if isinstance(content, list):  # some gateways return typed parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    usage = j.get("usage", {}) or {}
    if not content:
        raise LLMError("empty_content")
    return content, usage


# ============================================================
# Public API
# ============================================================
def chat(model_key: str,
         messages: list,
         max_tokens: int = 2048,
         temperature: float = 0.0,
         strip_reasoning: bool = True,
         enable_thinking: bool = False,
         retries: int = 3,
         timeout: int = None,
         return_usage: bool = False):
    """Send a chat request to the model named by `model_key`.

    messages: OpenAI-style [{"role": "system"/"user"/"assistant", "content": str}]
    enable_thinking: pass the optional template toggle to compatible servers.
        Other servers must be configured separately to suppress reasoning.
    Returns the assistant text (think stripped for reasoning models).
    If return_usage=True, returns (text, usage_dict).
    """
    cfg = resolve_model(model_key)
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    if not cfg.get("enabled", False):
        hint = cfg.get("env")
        how = (f"Set the environment variables {', '.join(hint)}." if hint
               else "Enable it in MODEL_REGISTRY.")
        raise LLMError(f"model '{model_key}' is not enabled. {how}")
    if not cfg.get("base_url"):
        raise LLMError(f"model '{model_key}' has no base_url.")

    last_err = ""
    for i in range(retries):
        try:
            content, usage = _call_openai_compatible(
                cfg, messages, max_tokens, temperature, timeout,
                enable_thinking=enable_thinking)
            if strip_reasoning and cfg.get("is_reasoning"):
                content = strip_think(content)
            content = (content or "").strip()
            if not content:
                last_err = "empty_content_after_strip"
                wait = 1.5 * (i + 1)
                _retry_log(model_key, i, retries, last_err, wait)
                time.sleep(wait)
                continue
            _usage_track_record(usage)
            return (content, usage) if return_usage else content
        except Exception as e:
            last_err = str(e) if isinstance(e, LLMError) else type(e).__name__
            wait = 1.5 * (i + 1)
            _retry_log(model_key, i, retries, last_err, wait)
            time.sleep(wait)
    raise LLMError(f"chat failed for '{model_key}' after {retries} retries: {last_err}")


def simple_chat(model_key: str, prompt: str, system: str = None, **kw):
    """Convenience wrapper for single-turn prompting."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return chat(model_key, messages, **kw)
