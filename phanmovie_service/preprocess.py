"""Prompt pre-processing.

Everything that rewrites a user prompt *before* it reaches a generation
pipeline lives here. Today that is one step:

* an external LLM (any OpenAI-compatible ``/chat/completions`` endpoint) is
  asked to rewrite the prompt according to ``_assets_/enhancement_guidance.md``.

Generation collects the rewrite before submitting the job. With multiple
candidate models or endpoints, partial answers from failed attempts are discarded.
PHANMOVIE_ENHANCER_PRIMARY_BASE_URL enables the private model. The external
models configured with PHANMOVIE_ENHANCER_BASE_URL and PHANMOVIE_ENHANCER_MODEL
run first by default. Set PHANMOVIE_ENHANCER_EXTERNAL_FIRST=false to try the
private model first. An explicit refusal stops all attempts. A valid rewrite
is required for generation.

The enhancer host is usually only reachable through an outbound proxy, which may
be SOCKS5 (``socks5h://``). Transport therefore uses ``urllib3`` (whose SOCKS
support needs only the already-present PySocks), not ``httpx`` — httpx would
need the ``socksio`` package, which is unavailable on hosts without PyPI access.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Iterator, Protocol, TypeVar

from app.cluster.monitoring import NSFW
from app.config import (
    DEFAULT_ENHANCER_CONNECT_TIMEOUT_S, DEFAULT_ENHANCER_MAX_TOKENS, DEFAULT_ENHANCER_PRIMARY_MODEL,
    DEFAULT_ENHANCER_PRIMARY_TIMEOUT_S, DEFAULT_ENHANCER_TIMEOUT_S, DEFAULT_ENHANCER_WRITE_TIMEOUT_S,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Default guidance file packaged alongside the service.
DEFAULT_GUIDANCE_PATH = os.path.join(PROJECT_ROOT, "_assets_", "enhancement_guidance.md")

#: Used when the guidance file is missing, so the feature degrades to something
#: sensible instead of failing on a fresh checkout.
DEFAULT_SYSTEM_PROMPT = (
    "You are a prompt engineer for the LTX-2.5 text-to-video model. "
    "Rewrite the user's prompt into one vivid, production-ready English video prompt. "
    "Preserve every explicit subject, action, count, colour, camera move and line of "
    "speech; never invent new characters or events. Describe shot type, action, "
    "environment, lighting, camera movement, mood and audio (ambient sound and spoken "
    "dialogue) in a single paragraph of 80-160 words. Output only the rewritten prompt, "
    "with no preamble, quotes, markdown or explanation."
)


class PreprocessError(RuntimeError):
    """The selected preprocessor could not produce a prompt."""

    def __init__(self, message: str, *, code: str = "E2099", model: str | None = None):
        super().__init__(message)
        self.code = code
        self.model = model
        self.diagnostics = ""

    def __str__(self):
        text = super().__str__()
        return f"{text} ({self.diagnostics})" if self.diagnostics else text


class _PromptRejected(PreprocessError):
    """A model refusal is terminal across all endpoints and models."""


_REFUSAL_MARKER = "[NSFW]"


def check_rewrite(text: str) -> None:
    if _REFUSAL_MARKER in text:
        raise _PromptRejected("prompt enhancer refused the request", code=NSFW)


def _checked_output(chunks: Iterator[str]) -> Iterator[str]:
    # Check across SSE deltas before any MSR parsing or endpoint failover.
    tail = ""
    for piece in chunks:
        window = tail + piece
        check_rewrite(window)
        tail = window[-(len(_REFUSAL_MARKER) - 1):]
        yield piece


class _EndpointUnavailable(PreprocessError):
    """The same request may succeed at a different enhancer endpoint."""


class EnhancerNotConfigured(PreprocessError):
    """No enhancer endpoint/model configured on this server."""


# ---------------------------------------------------------------------------
# Image inputs (i2v enhancement)
# ---------------------------------------------------------------------------

#: Cap on the data-url payload (before base64). Keeps memory + request size sane.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
_IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def image_to_data_url(uri: str) -> str:
    """Read a staged image and send its bytes inline to the enhancer."""
    import base64
    import mimetypes

    if not os.path.isabs(uri):
        raise PreprocessError("reference image must be an absolute local path", code="E1099")
    try:
        with open(uri, "rb") as fh:
            data = fh.read(MAX_IMAGE_BYTES + 1)
    except OSError as e:
        raise PreprocessError(f"could not read image {uri!r}: {e}", code="E5001") from e
    suffix = os.path.splitext(uri)[1].lower()

    if not data:
        raise PreprocessError(f"reference image is empty: {uri!r}", code="E1002")
    if len(data) > MAX_IMAGE_BYTES:
        raise PreprocessError(
            f"reference image is too large to inline ({len(data)} bytes > "
            f"{MAX_IMAGE_BYTES}): {uri!r}", code="E1003"
        )
    mime = _IMAGE_MIME_BY_EXT.get(suffix) or mimetypes.guess_type(f"x{suffix}")[0] or "image/png"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class AttemptRecorder(Protocol):
    def __call__(self, model: str, result: str, *, code: str | None = None,
                 intermediate: bool = False) -> None: ...


@dataclass(frozen=True)
class EnhancerConfig:
    """Where and how to call the rewrite model."""

    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    timeout_s: float = DEFAULT_ENHANCER_TIMEOUT_S
    temperature: float | None = None
    max_tokens: int | None = DEFAULT_ENHANCER_MAX_TOKENS
    guidance_path: str = DEFAULT_GUIDANCE_PATH
    #: Outbound proxy for the enhancer call. ``socks5h://host:port``,
    #: ``socks5://``, ``http://`` or ``https://``. Empty = direct.
    proxy: str = ""
    primary: EnhancerConfig | None = None
    require_completion: bool = False
    on_attempt: AttemptRecorder | None = None
    external_first: bool = True
    request_scope: Callable[[], AbstractContextManager] = nullcontext
    connect_timeout_s: float = DEFAULT_ENHANCER_CONNECT_TIMEOUT_S
    write_timeout_s: float = DEFAULT_ENHANCER_WRITE_TIMEOUT_S

    @property
    def configured(self) -> bool:
        return bool((self.primary and self.primary.configured) or (self.chat_urls and self.models))

    def candidates(self) -> Iterator[EnhancerConfig]:
        groups = (self, self.primary) if self.external_first else (self.primary, self)
        for group in groups:
            if group and group.chat_urls:
                for model in group.models:
                    yield replace(group, model=model, primary=None, on_attempt=self.on_attempt,
                                  request_scope=self.request_scope)

    @property
    def models(self) -> tuple[str, ...]:
        """Ordered CSV model names; ignore whitespace and empty entries."""
        return tuple(dict.fromkeys(name.strip() for name in self.model.split(",") if name.strip()))

    @property
    def chat_urls(self) -> tuple[str, ...]:
        """Chat-completions endpoints in configured priority order."""
        urls = []
        for entry in self.base_url.split(","):
            base = entry.strip().rstrip("/")
            if base:
                url = base if base.endswith("/chat/completions") else base + "/chat/completions"
                urls.append(url)
        return tuple(dict.fromkeys(urls))

    @property
    def chat_url(self) -> str:
        """Primary endpoint (also supports callers with a single base URL)."""
        urls = self.chat_urls
        return urls[0] if urls else ""


def config_from_settings(settings: Any) -> EnhancerConfig:
    """Only the external endpoint may fall back to ``OPENAI_API_KEY``."""
    api_key = getattr(settings, "enhancer_api_key", "") or os.environ.get("OPENAI_API_KEY", "")
    primary_url = (getattr(settings, "enhancer_primary_base_url", "") or "").strip()
    cfg = EnhancerConfig(
        base_url=getattr(settings, "enhancer_base_url", "") or "",
        model=getattr(settings, "enhancer_model", "") or "",
        api_key=api_key or "",
        connect_timeout_s=float(getattr(settings, "enhancer_connect_timeout_s", DEFAULT_ENHANCER_CONNECT_TIMEOUT_S)),
        write_timeout_s=float(getattr(settings, "enhancer_write_timeout_s", DEFAULT_ENHANCER_WRITE_TIMEOUT_S)),
        timeout_s=float(getattr(settings, "enhancer_timeout_s", DEFAULT_ENHANCER_TIMEOUT_S)),
        temperature=getattr(settings, "enhancer_temperature", None),
        max_tokens=getattr(settings, "enhancer_max_tokens", DEFAULT_ENHANCER_MAX_TOKENS),
        guidance_path=getattr(settings, "enhancer_guidance", "") or DEFAULT_GUIDANCE_PATH,
        proxy=(getattr(settings, "enhancer_proxy", "") or "").strip(),
        require_completion=bool(primary_url),
        external_first=getattr(settings, "enhancer_external_first", True),
    )
    if primary_url:
        primary_read = float(getattr(settings, "enhancer_primary_timeout_s", DEFAULT_ENHANCER_PRIMARY_TIMEOUT_S))
        # The direct endpoint retains its original shared connect/write timeout.
        primary_connect = min(10.0, primary_read)
        primary = replace(
            cfg, base_url=primary_url,
            model=(getattr(settings, "enhancer_primary_model", "") or "").strip() or DEFAULT_ENHANCER_PRIMARY_MODEL,
            connect_timeout_s=primary_connect, write_timeout_s=primary_connect, timeout_s=primary_read,
            api_key=(getattr(settings, "enhancer_primary_api_key", "") or "").strip(),
            proxy="",
        )
        return replace(cfg, primary=primary)
    return cfg


def ensure_configured(cfg: EnhancerConfig) -> None:
    if not cfg.configured:
        raise EnhancerNotConfigured(
            "prompt enhancer is not configured on this server; set "
            "PHANMOVIE_ENHANCER_PRIMARY_BASE_URL or PHANMOVIE_ENHANCER_BASE_URL and PHANMOVIE_ENHANCER_MODEL "
            "(use the corresponding API key if required)"
        )


_Result = TypeVar("_Result")


def _format_details(details: dict) -> str:
    return " ".join(f"{key}={value}" for key, value in details.items())


@contextmanager
def response_diagnostics() -> Iterator[dict]:
    """Attach the last endpoint's metadata to transport or output-validation failures."""
    details = {}
    try:
        yield details
    except PreprocessError as exc:
        if details:
            exc.diagnostics = _format_details(details)
            if exc.code == "E2007":
                exc.diagnostics = "empty prompt " + exc.diagnostics
            if exc.code in ("E2007", "E2009") and details.get("finish_reason") == "length":
                exc.code = "E2008"
        raise


def run_with_models(
    cfg: EnhancerConfig, attempt: Callable[[EnhancerConfig], _Result],
) -> tuple[_Result, str]:
    """Try a complete rewrite (including output validation) for each model."""
    ensure_configured(cfg)
    failures: list[str] = []
    last_code, last_model = "E2099", None
    for candidate in cfg.candidates():
        try:
            result = attempt(candidate)
        except PreprocessError as exc:
            exc.model = candidate.model
            rejected = isinstance(exc, _PromptRejected)
            if candidate.on_attempt:
                candidate.on_attempt(candidate.model, "warning" if rejected else "failed", code=exc.code)
            if rejected:
                raise
            last_code, last_model = exc.code, candidate.model
            failures.append(f"{candidate.model}: {exc}")
            # Never log provider response bodies, credentials or model text.
            logger.warning("enhancer model %s failed code=%s %s", candidate.model, exc.code, exc.diagnostics)
        else:
            if candidate.on_attempt:
                candidate.on_attempt(candidate.model, "succeeded")
            return result, candidate.model
    raise PreprocessError("all prompt enhancer models failed: " + "; ".join(failures),
                          code=last_code, model=last_model)


# ---------------------------------------------------------------------------
# Guidance file
# ---------------------------------------------------------------------------

_guidance_cache: dict[tuple[str, int, int], str] = {}
_guidance_lock = threading.Lock()


def load_guidance(path: str = "") -> str:
    """Read the guidance file, cached until its mtime/size changes.

    Editing the markdown takes effect on the next request; no restart needed.
    """
    path = path or DEFAULT_GUIDANCE_PATH
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        logger.warning("enhancer guidance %s not found; using built-in default", path)
        return DEFAULT_SYSTEM_PROMPT

    with _guidance_lock:
        cached = _guidance_cache.get(key)
        if cached is not None:
            return cached
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
    except OSError as e:
        logger.warning("could not read enhancer guidance %s: %s", path, e)
        return DEFAULT_SYSTEM_PROMPT
    if not text:
        logger.warning("enhancer guidance %s is empty; using built-in default", path)
        return DEFAULT_SYSTEM_PROMPT
    with _guidance_lock:
        # keep only the newest entry — the file is reloaded on every edit anyway
        _guidance_cache.clear()
        _guidance_cache[key] = text
    return text


# ---------------------------------------------------------------------------
# Chat-completions call (streamed)
# ---------------------------------------------------------------------------


def _headers(cfg: EnhancerConfig) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        # Ask for an unencoded stream so SSE lines come through as they are.
        "Accept-Encoding": "identity",
    }
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


def predict_prompt_len(duration: int | float | None = 5.0) -> int:
    """Target word count for the rewritten prompt, matched to clip length."""
    if duration is None:
        # Legacy requests and duration-head workflows may omit clip length.
        return 200
    return int(min(250, 15 * duration))


def _payload(
    cfg: EnhancerConfig,
    prompt: str,
    guidance: str,
    duration: int | float | None,
) -> dict[str, Any]:
    # t2v path: user content is a plain string.
    n_words = predict_prompt_len(duration)
    return _messages_payload(cfg, [
        {
            "role": "user",
            "content": f"""
# User's prompt:
{prompt}

# Task:
Enhance the user's prompt following the instructions. If the user didn't specify the video style, use "photorealistic live-action" by default. Output the enhanced prompt (< {n_words} words) directly without extra content.
""".strip()
        }
    ], guidance)


def _image_payload(
    cfg: EnhancerConfig,
    prompt: str,
    image_data_url: str,
    guidance: str,
    duration: int | float | None,
    last_image_data_url: str | None = None,
) -> dict[str, Any]:
    # i2v path: OpenAI/Gemini-style multi-part user message. Text first so
    # vision routers that read only the first text part still see the request.
    n_words = predict_prompt_len(duration)
    if last_image_data_url:
        task = (
            "You are given two images: the first is the opening frame and the second is the "
            "closing frame of the video. Enhance the user's prompt following the instructions so "
            "it describes the motion and camera work that carries the scene from the first image "
            "to the second. Pace the action across the whole clip: the second image's pose and framing "
            "must only be reached in the final moment, never early, and nothing should be held or "
            f"repeated at the end. Output the enhanced prompt (~{n_words} words) directly without extra content."
        )
    else:
        task = (
            "Read the reference image and enhance the user's prompt following the instructions. "
            f"Output the enhanced prompt (~{n_words} words) directly without extra content."
        )
    content = [
        {
            "type": "text",
            "text": f"""
# User's prompt:
{prompt}

# Task:
{task}
""".strip()
        },
    ]
    for url in (image_data_url, last_image_data_url):
        if url:
            content.append({
                "type": "image_url",
                "image_url": {"url": url},
                "min_pixels": 640 * 360,
                "max_pixels": 854 * 480,
            })
    return _messages_payload(cfg, [{"role": "user", "content": content}], guidance)


def _messages_payload(cfg: EnhancerConfig, user_message: Any, guidance: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": guidance},
            *user_message,
        ],
        "stream": True,
    }
    if cfg.temperature is not None:
        payload["temperature"] = cfg.temperature
    if cfg.max_tokens:
        payload["max_tokens"] = cfg.max_tokens
    return payload


@lru_cache(maxsize=16)
def _pool_with_write_timeout(pool_cls, write_timeout_s: float):
    """Keep the manager's HTTP, HTTPS or SOCKS transport and customize only request writes."""
    class WriteTimeoutConnection(pool_cls.ConnectionCls):
        def endheaders(self, *args, **kwargs):
            # HTTP connects lazily. Finish proxy negotiation and TLS under the
            # connect timeout before sending headers and body. urllib3 switches
            # the socket to its read timeout in getresponse().
            if self.sock is None:
                self.connect()
            self.sock.settimeout(write_timeout_s)
            return super().endheaders(*args, **kwargs)

        def send(self, data):
            try:
                return super().send(data)
            except TimeoutError as exc:
                # urllib3 may otherwise turn a send timeout into ReadTimeoutError.
                raise _EndpointUnavailable("enhancer write timed out", code="E2002") from exc

    class WriteTimeoutPool(pool_cls):
        ConnectionCls = WriteTimeoutConnection

    return WriteTimeoutPool


def _new_pool(cfg: EnhancerConfig):
    """Transport for one call: SOCKS-aware, TLS-verifying, proxy optional.

    ``urllib3`` is chosen over ``httpx`` because its SOCKS5 support only needs
    PySocks (already installed here), whereas httpx requires the ``socksio``
    package — which cannot be installed on a host without PyPI access. Plain
    ``http(s)://`` proxies work too, so one code path covers both.
    """
    import certifi
    import urllib3

    tls = {"cert_reqs": "CERT_REQUIRED", "ca_certs": certifi.where()}
    proxy = (cfg.proxy or "").strip()
    if not proxy:
        manager = urllib3.PoolManager(**tls)
    elif proxy.split("://", 1)[0].lower().startswith("socks"):
        from urllib3.contrib.socks import SOCKSProxyManager

        manager = SOCKSProxyManager(proxy, **tls)
    else:
        manager = urllib3.ProxyManager(proxy, **tls)
    if cfg.write_timeout_s != cfg.connect_timeout_s:
        # urllib3 shares the original mapping across managers.
        manager.pool_classes_by_scheme = {
            scheme: _pool_with_write_timeout(pool_cls, cfg.write_timeout_s)
            for scheme, pool_cls in manager.pool_classes_by_scheme.items()
        }
    return manager


def _open_stream(pool, cfg: EnhancerConfig, payload: dict[str, Any], url: str):
    """POST the request and return the streaming response (status unchecked)."""
    import urllib3

    if payload.get("stream"):
        payload = {**payload, "stream_options": {"include_usage": True}}
    return pool.request(
        "POST",
        url,
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(cfg),
        preload_content=False,
        retries=False,
        timeout=urllib3.Timeout(connect=cfg.connect_timeout_s, read=cfg.timeout_s),
    )


def _iter_lines(resp) -> Iterator[str]:
    """Yield decoded lines from a urllib3 streaming response."""
    buf = b""
    for chunk in resp.stream(amt=8192, decode_content=True):
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line.decode("utf-8", errors="replace").rstrip("\r")
    if buf:
        yield buf.decode("utf-8", errors="replace").rstrip("\r")


def _error_snippet(resp, body: bytes) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    return f"HTTP {resp.status}" + (f": {text[:400]}" if text else "")


def _record_response_details(obj: dict, details: dict) -> None:
    usage = obj.get("usage")
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens"):
            if isinstance(usage.get(key), int):
                details[key] = usage[key]
        breakdown = usage.get("completion_tokens_details")
        if isinstance(breakdown, dict) and isinstance(breakdown.get("reasoning_tokens"), int):
            details["reasoning_tokens"] = breakdown["reasoning_tokens"]

    choices = obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"]:
            reason = choice["finish_reason"]
            details["finish_reason"] = reason if reason in ("stop", "length", "content_filter", "tool_calls") else "other"
        message = choice.get("delta") or choice.get("message")
        if isinstance(message, dict) and message.get("reasoning_content"):
            details["saw_reasoning"] = True


def _iter_sse_deltas(resp, *, require_completion: bool, details: dict) -> Iterator[str]:
    """Yield ``choices[0].delta.content`` pieces from an SSE stream."""
    saw_text = finished = False
    for line in _iter_lines(resp):
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue  # ignores `event:` lines and keep-alives
        data = line[len("data:"):].strip()
        if not data:
            continue
        if data == "[DONE]":
            return
        try:
            obj = json.loads(data)
        except json.JSONDecodeError as exc:
            if require_completion:
                raise _EndpointUnavailable("enhancer stream contained invalid JSON", code="E2009") from exc
            logger.debug("enhancer: ignoring non-JSON SSE payload")
            continue
        if not isinstance(obj, dict):
            raise PreprocessError("prompt enhancer SSE payload must be a JSON object", code="E2009")
        _record_response_details(obj, details)
        if isinstance(obj.get("error"), dict):
            raise PreprocessError(f"enhancer error: {obj['error'].get('message') or obj['error']}")
        choices = obj.get("choices") or []
        if not choices:
            continue
        if not isinstance(choices, list) or not isinstance(choices[0], dict):
            raise PreprocessError("prompt enhancer SSE choices must contain objects", code="E2009")
        if choices[0].get("finish_reason"):
            finished = True
        piece = (choices[0].get("delta") or {}).get("content")
        if piece:
            if not isinstance(piece, str):
                raise PreprocessError("prompt enhancer SSE content must be text", code="E2009")
            saw_text = True
            yield piece
    if require_completion and saw_text and not finished:
        raise _EndpointUnavailable("enhancer stream ended before completion", code="E2010")


def _json_content(obj: dict[str, Any]) -> str:
    if not isinstance(obj, dict):
        raise PreprocessError("prompt enhancer response must be a JSON object", code="E2009")
    choices = obj.get("choices") or []
    if not choices:
        return ""
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise PreprocessError("prompt enhancer choices must contain objects", code="E2009")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise PreprocessError("prompt enhancer message must be an object", code="E2009")
    text = message.get("content") or ""
    if not isinstance(text, str):
        raise PreprocessError("prompt enhancer content must be text", code="E2009")
    return text


def _transport_code(exc: Exception, *, streaming: bool) -> str:
    from urllib3 import exceptions as errors

    if isinstance(exc, errors.MaxRetryError) and exc.reason is not None:
        exc = exc.reason
    if isinstance(exc, errors.ProxyError):
        exc = exc.original_error
    if isinstance(exc, errors.NewConnectionError):
        return "E2011"
    if isinstance(exc, errors.ConnectTimeoutError):
        return "E2001"
    # With equal connect/write budgets urllib3 uses its own connection class.
    # It wraps sendall timeouts in ProtocolError, and reads in ReadTimeoutError.
    if not streaming and isinstance(exc, errors.ProtocolError) and any(isinstance(arg, TimeoutError) for arg in exc.args):
        return "E2002"
    if isinstance(exc, (errors.ReadTimeoutError, TimeoutError)):
        return "E2003"
    return "E2010" if streaming else "E2011"


def _response_chunks(
    cfg: EnhancerConfig, payload: dict[str, Any], url: str, *, require_completion: bool, details: dict,
) -> Iterator[str]:
    """Send one request and decode either SSE or a single JSON response."""
    import urllib3

    streaming = False
    try:
        with _new_pool(cfg) as pool, cfg.request_scope(), _open_stream(pool, cfg, payload, url) as resp:
            if resp.status >= 400:
                try:
                    body = resp.read()
                except (urllib3.exceptions.HTTPError, OSError):
                    body = b""
                message = "prompt enhancer request failed: " + _error_snippet(resp, body)
                if resp.status == 429 or 500 <= resp.status < 600:
                    raise _EndpointUnavailable(message, code="E2005" if resp.status == 429 else "E2006")
                raise PreprocessError(message, code="E2004" if resp.status == 413 else "E2012")

            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in ctype:
                streaming = True
                deltas = _iter_sse_deltas(resp, require_completion=require_completion, details=details)
                yield from _checked_output(deltas)
                return
            try:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                hint = " — check PHANMOVIE_ENHANCER_BASE_URL" if "html" in ctype else ""
                raise PreprocessError(
                    f"prompt enhancer returned an unreadable response (content-type={ctype or 'unknown'}){hint}",
                    code="E2009",
                ) from exc
            if not isinstance(obj, dict):
                raise PreprocessError("prompt enhancer response must be a JSON object", code="E2009")
            _record_response_details(obj, details)
            if isinstance(obj.get("error"), dict):
                raise PreprocessError(f"enhancer error: {obj['error'].get('message') or obj['error']}")
            text = _json_content(obj)
            if text:
                check_rewrite(text)
                yield text
    except (ValueError, TypeError, AttributeError, IndexError) as exc:
        raise PreprocessError(f"prompt enhancer returned an invalid response: {exc}", code="E2009") from exc
    except (urllib3.exceptions.HTTPError, OSError) as exc:
        raise _EndpointUnavailable(f"prompt enhancer unreachable: {exc}",
                                   code=_transport_code(exc, streaming=streaming)) from exc


def _chat_chunks(cfg: EnhancerConfig, payload: dict[str, Any], details: dict) -> Iterator[str]:
    ensure_configured(cfg)
    urls = cfg.chat_urls
    for index, url in enumerate(urls, start=1):
        details.clear()
        details.update(
            endpoint=f"{index}/{len(urls)}", max_tokens=payload.get("max_tokens", "default"),
            finish_reason="unknown", prompt_tokens="unknown", completion_tokens="unknown",
            reasoning_tokens="unknown", saw_reasoning=False,
        )
        chunks = _response_chunks(cfg, payload, url, require_completion=cfg.require_completion or len(urls) > 1,
                                  details=details)
        if len(urls) == 1:
            yield from chunks
            return
        try:
            # Commit a single complete response before exposing any text to the caller.
            pieces = _checked_chunks(chunks)
        except _EndpointUnavailable as exc:
            if index == len(urls):
                raise
            logger.warning("enhancer endpoint %d/%d failed for model %s code=%s (%s)",
                           index, len(urls), cfg.model, exc.code, _format_details(details))
            # run_with_models records the final address after output validation.
            if cfg.on_attempt:
                cfg.on_attempt(cfg.model, "failed", code=exc.code, intermediate=True)
        else:
            yield from pieces
            return


def _iter_enhance_once(
    prompt: str,
    *,
    cfg: EnhancerConfig,
    guidance: str | None = None,
    image_data_url: str | None = None,
    last_image_data_url: str | None = None,
    duration: int | float | None = None,
) -> Iterator[str]:
    """Stream the rewritten prompt piece by piece.

    ``image_data_url`` switches the request to the i2v path: the reference is
    already inlined as a ``data:`` URL and
    attached to the user message, so the model sees what the video starts from.
    ``last_image_data_url`` (with ``image_data_url``) adds the closing frame of a
    first/last-frame request.

    ``duration`` (clip length in seconds, when the caller knows it) shapes the
    prompt-length hint folded into the instruction — see :func:`predict_prompt_len`.

    Works with servers that honour ``stream=true`` (SSE) and with those that
    answer with a single JSON body regardless — the latter is detected from the
    response content type and yielded as one chunk.
    """
    guidance = guidance if guidance is not None else load_guidance(cfg.guidance_path)
    if image_data_url:
        payload = _image_payload(cfg, prompt, image_data_url, guidance, duration, last_image_data_url)
    else:
        payload = _payload(cfg, prompt, guidance, duration)

    with response_diagnostics() as details:
        nonempty = False
        for piece in _chat_chunks(cfg, payload, details):
            nonempty = nonempty or bool(piece.strip())
            yield piece
        if not nonempty:
            raise PreprocessError("prompt enhancer returned an empty prompt", code="E2007")


def chat_once(cfg: EnhancerConfig, payload: dict[str, Any], *, response_details: dict | None = None) -> str:
    """Request a stream and join its content into one answer for callers such as MSR."""
    details = {} if response_details is None else response_details
    return "".join(_chat_chunks(cfg, {**payload, "stream": True}, details))


def _checked_chunks(chunks: Iterator[str]) -> list[str]:
    pieces = list(chunks)
    if not any(piece.strip() for piece in pieces):
        raise PreprocessError("prompt enhancer returned an empty prompt", code="E2007")
    return pieces


def iter_enhance(
    prompt: str, *, cfg: EnhancerConfig, guidance: str | None = None,
    image: str | None = None, duration: int | float | None = None,
) -> Iterator[str]:
    """Stream one model; buffer multiple candidates until a rewrite succeeds.

    Failed candidates must never leak partial text into the next model's output.
    """
    ensure_configured(cfg)
    guidance = guidance if guidance is not None else load_guidance(cfg.guidance_path)
    data_url = image_to_data_url(image) if image else None
    if not cfg.primary and len(cfg.models) == 1 and cfg.on_attempt is None:
        yield from _iter_enhance_once(
            prompt, cfg=replace(cfg, model=cfg.models[0]), guidance=guidance,
            image_data_url=data_url, duration=duration,
        )
        return
    pieces, _ = run_with_models(cfg, lambda candidate: list(_iter_enhance_once(
        prompt, cfg=candidate, guidance=guidance, image_data_url=data_url, duration=duration)))
    yield from pieces


def enhance_with_model(
    prompt: str, *, cfg: EnhancerConfig, guidance: str | None = None,
    image: str | None = None, duration: int | float | None = None,
    last_image: str | None = None,
) -> tuple[str, str]:
    """Return the complete rewrite and the model that actually succeeded."""
    ensure_configured(cfg)
    guidance = guidance if guidance is not None else load_guidance(cfg.guidance_path)
    data_url = image_to_data_url(image) if image else None
    last_data_url = image_to_data_url(last_image) if image and last_image else None
    pieces, model = run_with_models(cfg, lambda candidate: list(_iter_enhance_once(
        prompt, cfg=candidate, guidance=guidance, image_data_url=data_url,
        last_image_data_url=last_data_url, duration=duration)))
    return "".join(pieces), model


def enhance(
    prompt: str,
    *,
    cfg: EnhancerConfig,
    guidance: str | None = None,
    image: str | None = None,
    duration: int | float | None = None,
) -> str:
    """Return the first successful complete rewrite in model priority order.

    The model's output is returned exactly as produced — formatting, preamble
    and all. Constraining the model is the guidance file's job; nothing here
    second-guesses it.
    """
    text, _ = enhance_with_model(
        prompt, cfg=cfg, guidance=guidance, image=image, duration=duration)
    return text


# ---------------------------------------------------------------------------
# Workflow dispatch (the generation path)
# ---------------------------------------------------------------------------

#: Workflows that accept prompt pre-processing. Adding a workflow here is all
#: that is needed for ``preprocess_prompt=true`` to be accepted for it.
PREPROCESSORS: dict[str, str] = {
    # Plain text-to-video: the rewrite only sees the text prompt.
    "ti2vid_two_stages": "llm_rewrite",
    # DFR high-quality: same plain prompt rewrite as ti2vid (plus first frame).
    "dfr_high_quality": "llm_rewrite",
    # Multi-subject reference: one structured call covers every image slot.
    "msr_two_stages": "msr_llm_rewrite",
    "dfr_msr": "msr_llm_rewrite",
}


def supports(workflow_name: str) -> bool:
    return workflow_name in PREPROCESSORS


def run_for_job(
    workflow_name: str,
    prompt: str,
    settings: Any,
    image: str | None = None,
    duration: int | float | None = None,
    msr_refs: Any = None,
    last_image: str | None = None,
    on_attempt: AttemptRecorder | None = None,
    request_scope: Callable[[], AbstractContextManager] = nullcontext,
) -> tuple[str, dict[str, Any]]:
    """Rewrite ``prompt`` for ``workflow_name``.

    When the request carries an ``image`` field (i2v), it is attached so the
    model can ground the rewrite in the first frame. ``duration`` (seconds) is
    passed through to the prompt-length hint. For the MSR workflow the caller
    passes ``msr_refs`` (``preprocess_msr.MsrReferences``) instead of ``image``,
    and the rewrite comes back in the numbered ``ImageN:`` block format the
    pipeline expects. Returns ``(enhanced_prompt, info)`` where ``info`` is
    JSON-friendly and stored on the job.
    """
    kind = PREPROCESSORS.get(workflow_name)
    if kind is None:
        raise PreprocessError(f"workflow {workflow_name!r} has no prompt preprocessor")

    cfg = replace(config_from_settings(settings), on_attempt=on_attempt, request_scope=request_scope)
    if kind == "msr_llm_rewrite":
        from phanmovie_service import preprocess_msr

        if msr_refs is None:
            raise PreprocessError(
                f"workflow {workflow_name!r} requires msr_refs for prompt pre-processing"
            )
        return preprocess_msr.enhance_msr(
            prompt, msr_refs, cfg=cfg, workflow_name=workflow_name, duration=duration
        )
    if kind != "llm_rewrite":
        raise PreprocessError(f"unknown preprocessor {kind!r} for workflow {workflow_name!r}")

    enhanced, model = enhance_with_model(
        prompt, cfg=cfg, image=image, duration=duration, last_image=last_image)
    logger.info(
        "preprocessed prompt for %s with %s (%d -> %d chars)%s",
        workflow_name, model, len(prompt), len(enhanced),
        (" [+first+last image]" if last_image else " [+image]") if image else "",
    )
    return enhanced, {
        "kind": kind,
        "model": model,
        "with_image": bool(image),
        "with_last_image": bool(image and last_image),
        "original_prompt": prompt,
        "enhanced_prompt": enhanced,
    }


__all__ = [
    "DEFAULT_GUIDANCE_PATH",
    "DEFAULT_SYSTEM_PROMPT",
    "EnhancerConfig",
    "EnhancerNotConfigured",
    "PREPROCESSORS",
    "PreprocessError",
    "chat_once",
    "check_rewrite",
    "config_from_settings",
    "enhance",
    "enhance_with_model",
    "ensure_configured",
    "image_to_data_url",
    "iter_enhance",
    "load_guidance",
    "predict_prompt_len",
    "run_for_job",
    "run_with_models",
    "supports",
]
