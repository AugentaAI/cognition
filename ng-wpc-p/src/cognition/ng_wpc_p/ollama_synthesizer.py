"""Local Ollama chat adapter. Uses the same claim rendering and parsing
as LlmSynthesizer. Transport and parsing failures propagate to the caller."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from cognition.llm_transport import post_json, resolve_timeout

from . import prompts
from .model_io import span_text, claims_from_content, render_messages
from .segment import ClaimUnit
from .synthesizer import SynthesisResult

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT = 120.0


def _http_post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    return post_json(url, body, headers, timeout, label="Ollama /api/chat", local_only=True)


@dataclass
class OllamaSynthesizer:
    """Local chat adapter. Invalid replies and transport failures raise errors."""

    host: str = DEFAULT_HOST
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    prompt_version: str = prompts.DEFAULT_PROMPT_VERSION
    render: Callable[[ClaimUnit, Sequence[str], str], List[dict]] = field(default=render_messages)
    _post: Callable[[str, dict, dict, float], dict] = field(default=_http_post, repr=False)

    backend = "ollama"
    granularity = "unit"

    def source_text(self, unit: ClaimUnit) -> str:
        """Return exactly the rendered source used by the grounding check."""
        return span_text(unit)

    def synthesize(self, unit: ClaimUnit, context: Sequence[str] = ()) -> SynthesisResult:
        if not unit.joined_text():
            return SynthesisResult(dropped_as_noise=list(unit.seqs))

        messages = self.render(unit, context, self.prompt_version)
        # `format: "json"` is Ollama's structured-output flag -- the local analogue of the
        # gateway's `response_format: {"type": "json_object"}`. `stream: false` because a
        # streamed response arrives as newline-delimited fragments, and this call wants one
        # document; without it the body would not be parseable JSON at all.
        body = {"model": self.model, "messages": messages, "stream": False, "format": "json"}
        url = f"{self.host.rstrip('/')}/api/chat"
        response = self._post(url, body, {"Content-Type": "application/json"}, self.timeout)
        try:
            content = response["message"]["content"]
        except (KeyError, TypeError) as e:
            raise RuntimeError(f"malformed Ollama /api/chat response: {response!r}") from e
        return claims_from_content(content, unit, source="Ollama /api/chat")


def resolve_ollama_synthesizer(spec: Optional[dict] = None) -> OllamaSynthesizer:
    """Build an `OllamaSynthesizer`, env-first for anything not given explicitly.

    Unlike `resolve_synthesizer`, this NEVER raises for missing config: a local daemon at the
    default host is a sensible default in a way a paid external endpoint is not. A daemon that
    is not actually running surfaces later, as a `RuntimeError` from the first call, which is
    exactly what the fallback ladder is for.
    """
    spec = spec or {}
    timeout = resolve_timeout(spec.get("timeout") or os.getenv("WPC_P_OLLAMA_TIMEOUT"),
                              default=DEFAULT_TIMEOUT)
    return OllamaSynthesizer(
        host=spec.get("host") or os.getenv("OLLAMA_HOST") or DEFAULT_HOST,
        model=spec.get("model") or os.getenv("WPC_P_OLLAMA_MODEL") or DEFAULT_MODEL,
        timeout=timeout,
        prompt_version=spec.get("prompt_version") or os.getenv(
            "WPC_P_PROMPT_VERSION", prompts.DEFAULT_PROMPT_VERSION))
