"""Require explicit consent for external model requests.

A caller-specific setting overrides AUGENTA_ALLOW_EXTERNAL_MODEL. Only
the value "on" grants consent. Credentials alone never grant permission."""
from __future__ import annotations

import os
import sys
import urllib.parse
from typing import Optional

PLATFORM_ENV = "AUGENTA_ALLOW_EXTERNAL_MODEL"
_ON = "on"

LOCAL = "local"
FIRST_PARTY = "first-party"
THIRD_PARTY = "third-party"

# These host suffixes affect the diagnostic only. They cannot establish ownership.
_FIRST_PARTY_HOST_SUFFIXES = (".openai.azure.com", ".cognitiveservices.azure.com",
                              ".services.ai.azure.com", ".inference.ai.azure.com")


class ConsentError(RuntimeError):
    """A caller tried to use a remote model without explicit consent."""


def _is_on(name: str) -> Optional[bool]:
    """`True`/`False` for a SET variable, `None` for an unset or empty one.

    The tri-state is what makes precedence work: a per-caller override set to `off` must BEAT a
    platform-wide `on` (that is what an override is for), while an unset override must fall
    through to the platform value rather than reading as a denial. Empty counts as unset -- it is
    what a declared-but-unfilled deploy param renders as, so there is no operator intent there.
    """
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return None
    return raw == _ON


def _host(url: str) -> str:
    """The lowercased hostname of `url`, or "" if there is not one to read.

    Falls back to the leading authority segment for a scheme-less string, which is what a
    half-pasted endpoint looks like. Never raises: a destination this cannot parse must land on
    the fail-closed class, not take down the caller that was about to be refused anyway.
    """
    raw = (url or "").strip()
    try:
        host = urllib.parse.urlsplit(raw).hostname
    except ValueError:                                  # malformed IPv6 literal, bad port
        host = None
    if host:
        return host.lower()
    authority = raw.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    return authority.rsplit("@", 1)[-1].split(":", 1)[0].lower()


def classify_destination(url: str, *, local_only: bool = False) -> str:
    """Choose the explanation for a blocked request from the parsed hostname.

    Both remote classes require the same consent. Only a caller that has
    independently verified a local destination may pass local_only=True."""
    if local_only:
        return LOCAL
    host = _host(url)
    if host and any(host == suffix[1:] or host.endswith(suffix)
                    for suffix in _FIRST_PARTY_HOST_SUFFIXES):
        return FIRST_PARTY
    return THIRD_PARTY


def acknowledgement_required(destination: str) -> bool:
    """Require consent for every destination except an explicitly local one."""
    return destination != LOCAL


def external_model_allowed(*, override_env: Optional[str] = None) -> bool:
    """Apply the caller override, then the shared setting, defaulting to denial."""
    if override_env:
        specific = _is_on(override_env)
        if specific is not None:
            return specific
    return bool(_is_on(PLATFORM_ENV))


def require_external_model(caller: str, *, override_env: Optional[str] = None,
                           detail: str = "", destination: Optional[str] = None) -> None:
    """Raise ConsentError with the relevant settings and caller-supplied data description."""
    if external_model_allowed(override_env=override_env):
        return
    what = f" ({detail})" if detail else ""
    override = f" or {override_env}=on" if override_env else ""
    ruling = ""
    if destination == FIRST_PARTY:
        ruling = ("Even a model deployment in your own cloud tenant processes text remotely. "
                  "The client cannot verify resource ownership. ")
    raise ConsentError(
        f"{caller} would send tenant-derived text to an EXTERNAL model API{what}. {ruling}This "
        f"deployment has not acknowledged that boundary: set {PLATFORM_ENV}=on{override}. "
        "Local backends (Ollama) "
        "and non-LLM stubs cross no boundary and need no acknowledgement.")


def warn_external_model_blocked(caller: str, *, override_env: Optional[str] = None,
                                consequence: str = "the layer is disabled") -> None:
    """The soft counterpart: say clearly why a layer is off. For callers whose posture is to
    DEGRADE rather than raise, where silence would be indistinguishable from "not configured"
    and would send the operator hunting for a missing key that is already there.
    """
    override = f" (or {override_env})" if override_env else ""
    print(f"[llm-transport] {caller}: {PLATFORM_ENV}{override} is not 'on', so sending "
          f"tenant-derived text to an external model API is not acknowledged for this "
          f"deployment -- {consequence}.",
          file=sys.stderr)
