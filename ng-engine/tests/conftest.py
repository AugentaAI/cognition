"""Shared test fixtures.

`HashingEmbedder` is a deterministic, dependency-free stand-in for BGE-M3: it
hashes word tokens into a fixed-dimension bag-of-words vector and L2-normalizes.
Observations sharing vocabulary land close in cosine space, so the graph and
membrane stages behave like they would with a real embedder — without a
multi-gigabyte model download or any nondeterminism.
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Sequence

import numpy as np
import pytest

from cognition.ng_engine._kernel.models import Observation

_TOK = re.compile(r"[a-z0-9]+")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with a zero-safe denominator."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class HashingEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOK.findall(text.lower()):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return l2_normalize(out)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


def _obs(oid: str, user: str, text: str, session: str = None) -> Observation:
    return Observation(
        observation_id=oid,
        source_user=user,
        timestamp="2026-06-11T00:00:00Z",
        text=text,
        metadata={"session_id": session, "corpus_id": "corpus-test"},
    )


@pytest.fixture
def observations() -> List[Observation]:
    """Three clear topics, contributed by several users, with paraphrase variants.
    User IDs are synthetic names with six-character hex suffixes.
    """
    rows = [
        # topic: indentation (users alice, bob)
        _obs("o1", "alice-aaa111", "Alice prefers tabs over spaces for indentation"),
        _obs("o2", "bob-bbb222", "Use tabs not spaces when indenting source code"),
        _obs("o3", "alice-aaa111", "Indentation should use tabs rather than spaces"),
        _obs("o4", "carol-ccc333", "The team standard is tabs for indentation in files"),
        # topic: testing (users bob, carol)
        _obs("o5", "bob-bbb222", "Always write unit tests alongside new code"),
        _obs("o6", "carol-ccc333", "Code changes must include tests for correctness"),
        _obs("o7", "alice-aaa111", "Prioritize test coverage when making code changes"),
        _obs("o8", "bob-bbb222", "Add tests to verify behavior before merging code"),
        # topic: cache tuning (users carol, alice)
        _obs("o9", "carol-ccc333", "Optimize hot loops for cache locality on macOS"),
        _obs("o10", "alice-aaa111", "Tune the tile size to fit L1 and L2 cache"),
        _obs("o11", "bob-bbb222", "Cache aware tiling improves numerical kernels"),
        _obs("o12", "carol-ccc333", "Blocking for the L2 cache speeds up matrix multiply"),
    ]
    return rows


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    """Seal the suite against a developer's exported LLM credentials.

    Clear inherited keys so tests cannot accidentally make metered requests.

    Autouse fixtures resolve before explicitly-requested ones, so a test that wants the layer on
    (test_ng_llm_openrouter's `llm_env`) still sets these afterwards and wins.
    """
    for var in ("NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_API_KEY",
                "NEUROGENESIS_LLM_MODEL", "NEUROGENESIS_LLM_REASONING_EFFORT",
                "NEUROGENESIS_LLM_TIMEOUT", "NEUROGENESIS_LLM_MAX_TOKENS",
                "NEUROGENESIS_LLM_GATE",
                # Clear the fallback API key as well.
                "OPENROUTER_API_KEY",
                # Ignored by `build_llm`, but each one still emits a deprecation warning that would
                # pollute the stderr assertions in the transport tests.
                "NEUROGENESIS_LLM_AZURE_ENDPOINT", "NEUROGENESIS_LLM_AZURE_API_KEY"):
        monkeypatch.delenv(var, raising=False)


#: The tenancy-boundary consent control (`cognition.llm_transport.consent`). `build_llm` now returns None
#: unless egress is acknowledged, and `post_json` refuses at the wire — so every test that
#: exercises the prose layer's MECHANICS (endpoint normalization, auth, reasoning effort, the
#: member cap) needs the acknowledgement, while none of them is ABOUT consent.
#:
#: Granted here once rather than in forty tests, and granted EXPLICITLY rather than by patching
#: the check away: a test that neuters the gate stops proving the gate is wired, and this file
#: would become the one place a regression could hide. `test_ng_llm_consent.py` opts back out.
_CONSENT_ENV = ("AUGENTA_ALLOW_EXTERNAL_MODEL", "NEUROGENESIS_ALLOW_EXTERNAL_MODEL")


@pytest.fixture(autouse=True)
def _external_model_consent(monkeypatch, request):
    for var in _CONSENT_ENV:
        monkeypatch.delenv(var, raising=False)
    if "consent" not in request.node.fspath.basename:
        monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")


#: The engram prose layer's switch, off by default. Every test that exercises the
#: layer's MECHANICS needs it on, and none of them is ABOUT the switch, so it is turned on here
#: once, the way consent is above. With no key (stripped by `_no_live_llm`) the layer still
#: builds nothing, so this changes no other test. `test_ng_prose_switch.py` opts back out, and
#: starts from unset rather than from whatever the developer's shell exported.
@pytest.fixture(autouse=True)
def _engram_prose_on(monkeypatch, request):
    if "prose_switch" in request.node.fspath.basename:
        monkeypatch.delenv("NEUROGENESIS_LLM_PROSE", raising=False)
    else:
        monkeypatch.setenv("NEUROGENESIS_LLM_PROSE", "on")
