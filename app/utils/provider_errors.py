"""Translate model SDK errors into safe, provider-neutral diagnostics."""

from dataclasses import dataclass

import httpx
from google.genai.errors import APIError as GeminiError
from groq import APIError as GroqError, APITimeoutError as GroqTimeout
try:
    from openai import APIError as OpenAIError, APITimeoutError as OpenAITimeout
except ImportError:
    class OpenAIError(Exception):
        """Fallback when the optional OpenAI SDK is not installed."""

    class OpenAITimeout(OpenAIError):
        """Fallback OpenAI timeout type."""


@dataclass(frozen=True)
class ProviderFailure:
    """Normalized provider error category and safe message."""
    status_code: int
    detail: str
    upstream_status: int | None = None
    retry_after: str | None = None


def provider_failure(error: Exception) -> ProviderFailure | None:
    """Maps a provider SDK exception to a normalized safe failure category."""
    upstream = error
    while not isinstance(upstream, (GroqError, OpenAIError, GeminiError, httpx.TimeoutException)):
        upstream = upstream.__cause__
        if upstream is None:
            return None

    status = getattr(upstream, "status_code", None)
    if status is None and isinstance(upstream, GeminiError):
        status = upstream.code
    if isinstance(upstream, (GroqTimeout, OpenAITimeout, httpx.TimeoutException)) or status in (408, 504):
        return ProviderFailure(504, "The model provider did not respond in time. Please try again.", status)
    if status == 429:
        response = getattr(upstream, "response", None)
        retry_after = getattr(response, "headers", {}).get("retry-after", "").strip()
        retry_after = retry_after if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) < 6 else None
        detail = "The model provider rate limit was reached. Please try again later."
        if getattr(upstream, "code", None) == "insufficient_quota":
            detail = "The model provider quota is exhausted. Check the server's API usage or billing."
        return ProviderFailure(429, detail, status, retry_after)
    if status in (401, 403):
        return ProviderFailure(502, "The model provider rejected the server credentials or permissions.", status)
    if status == 413 or (status == 400 and (
        getattr(upstream, "code", None) == "context_length_exceeded"
        or "input token count exceeds" in str(upstream).casefold()
    )):
        return ProviderFailure(413, "The input exceeded the model provider's size limit. Try a shorter document.", status)
    return ProviderFailure(502, "The model provider could not complete the request. Please try again.", status)


def is_provider_input_too_large(error: Exception) -> bool:
    """Checks whether the provider rejected the request because it was too large."""
    failure = provider_failure(error)
    return failure is not None and failure.status_code == 413