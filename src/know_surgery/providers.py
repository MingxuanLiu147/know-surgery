"""Server-side OpenAI-compatible providers shared by planning and tool calling."""

from __future__ import annotations

import asyncio
from http.client import HTTPException
import json
import os
import re
import time
from typing import Any
from urllib import error, request
from urllib.parse import urlsplit, urlunsplit


# id -> label, key variable, URL variable, model variable, default URL and model
REMOTE = {
    "openai": (
        "OpenAI GPT",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_AGENT_MODEL",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
    ),
    "deepseek": (
        "DeepSeek",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_AGENT_MODEL",
        "https://api.deepseek.com",
        "deepseek-chat",
    ),
    "custom": (
        "Custom OpenAI-Compatible",
        "CUSTOM_LLM_API_KEY",
        "CUSTOM_LLM_BASE_URL",
        "CUSTOM_LLM_MODEL",
        "",
        "",
    ),
}


PROBE_TIMEOUT_SECONDS = 15
_KEY_VARS = {spec[1] for spec in REMOTE.values()}
_URL_VARS = {spec[2] for spec in REMOTE.values()} | {
    "http_proxy",
    "https_proxy",
    "all_proxy",
}


class ProviderError(RuntimeError):
    """Client-safe diagnostic. Upstream response bodies may contain credentials."""


def public_text(text: str) -> str:
    for name, value in os.environ.items():
        value = value.strip()
        if not value:
            continue
        if name in _KEY_VARS or (
            len(value) >= 8 and re.search(r"TOKEN|PASSWORD|API_KEY|SECRET", name)
        ):
            text = text.replace(value, "[redacted]")
        elif name in _URL_VARS or name.lower() in _URL_VARS:
            if endpoint := value.rstrip("/"):
                text = text.replace(endpoint, "[endpoint]")
    text = re.sub(
        r"""(?i)\b(?:[\w-]*api[_-]?key|access_token)["']?\s*[:=]\s*["']?[^\s"',}]+""",
        "[redacted credential]",
        text,
    )
    return re.sub(
        r"""(?i)\bauthorization["']?\s*[:=]\s*["']?[^\r\n"',}]+""",
        "[redacted header]",
        text,
    )


def public_value(value: Any) -> Any:
    if isinstance(value, str):
        return public_text(value)
    if isinstance(value, list):
        return [public_value(item) for item in value]
    if isinstance(value, dict):
        return {
            public_text(str(key)): public_value(item)
            for key, item in value.items()
            if not re.fullmatch(
                r"(?:authorization|[\w-]*api[_-]?key|access_token)", str(key), re.I
            )
        }
    return value


def _settings(provider: str):
    label, key_var, url_var, model_var, default_url, default_model = REMOTE[provider]
    url = os.getenv(url_var, "").strip() or default_url
    model = os.getenv(model_var, "").strip() or default_model
    key = os.getenv(key_var, "").strip()
    if provider == "custom":
        label = os.getenv("CUSTOM_LLM_LABEL", "").strip() or label
        key = key or "local"
    return label, url, model, key


def provider_info(provider: str) -> dict[str, Any]:
    if provider == "local":
        return dict(
            id=provider,
            label="Deterministic local",
            configured=True,
            model="registry-rules-v1",
            base_url_host=None,
            env_hints=[],
            key_source=None,
            browser_key_required=False,
        )
    label, url, model, key = _settings(provider)
    _, key_var, url_var, model_var, _, _ = REMOTE[provider]
    try:
        parsed = urlsplit(url)
        host = parsed.netloc.rsplit("@", 1)[-1] if parsed.hostname else None
    except ValueError:
        host = None
    return dict(
        id=provider,
        label=public_text(label),
        configured=bool(url and model and key),
        model=public_text(model) or None,
        base_url_host=public_text(host) if host else None,
        env_hints=[
            url_var,
            model_var,
            key_var,
            *(["CUSTOM_LLM_LABEL"] if provider == "custom" else []),
        ],
        key_source=key_var,
        browser_key_required=False,
    )


def chat_message(provider: str, body: dict, *, timeout: float) -> dict:
    if provider not in REMOTE:
        raise ProviderError("Select a remote provider.")
    _, url, model, key = _settings(provider)
    if not (url and model and key):
        raise ProviderError("Provider is not configured on the server.")
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ProviderError("Invalid provider endpoint configuration.")
        endpoint = urlunsplit(
            (
                parsed.scheme,
                parsed.netloc,
                parsed.path.rstrip("/") + "/chat/completions",
                parsed.query,
                "",
            )
        )
        req = request.Request(
            endpoint,
            data=json.dumps({**body, "model": model}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        req.add_unredirected_header("Authorization", f"Bearer {key}")
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ProviderError("Provider response is too large.")
        message = json.loads(raw)["choices"][0]["message"]
        if not isinstance(message, dict):
            raise ValueError
        return message
    except error.HTTPError as exc:
        raise ProviderError(f"Provider returned HTTP {exc.code}.") from None
    except (TimeoutError, error.URLError) as exc:
        if isinstance(exc, TimeoutError) or isinstance(
            getattr(exc, "reason", None), TimeoutError
        ):
            raise ProviderError("Provider connection timed out.") from None
        raise ProviderError("Could not reach the provider.") from None
    except (ValueError, TypeError, KeyError, IndexError, OSError, HTTPException):
        raise ProviderError("Invalid provider configuration or response.") from None


def _probe(provider: str) -> dict:
    start = time.monotonic()
    problem = None
    try:
        if provider != "local":
            message = chat_message(
                provider,
                {
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "temperature": 0,
                    "max_tokens": 8,
                },
                timeout=PROBE_TIMEOUT_SECONDS,
            )
            if (
                not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ProviderError("Provider returned an empty reply.")
    except ProviderError as exc:
        problem = str(exc)
    return _probe_result(provider, start, problem)


def _probe_result(provider: str, start: float, problem: str | None) -> dict:
    return dict(
        ok=problem is None,
        provider=provider,
        model=provider_info(provider)["model"],
        latency_ms=round((time.monotonic() - start) * 1000),
        error=problem,
    )


async def probe_provider(provider: str) -> dict:
    if provider == "local":
        return _probe(provider)
    start = time.monotonic()
    try:
        # DNS and multiple address attempts can outlast an individual socket timeout.
        return await asyncio.wait_for(
            asyncio.to_thread(_probe, provider), PROBE_TIMEOUT_SECONDS
        )
    except TimeoutError:
        return _probe_result(provider, start, "Provider connection timed out.")
