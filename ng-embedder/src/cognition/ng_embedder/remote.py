"""Remote-only BGE-M3 through private same-model OpenRouter provider failover.

The stored fingerprint and normalization are unchanged. Every nonempty batch, including one
text, goes remote. Configuration, consent, provider and validation failures are surfaced; CPU
inference is never constructed or used. Token counting uses only the model tokenizer.
"""
from __future__ import annotations

import os
import json
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

REMOTE_ENV = "NG_EMBEDDER_REMOTE"
#: The embedder's own consent override, winning over `AUGENTA_ALLOW_EXTERNAL_MODEL` in both
#: directions when set, so claim text can be kept off a third-party embedder without stopping
#: synthesis.
CONSENT_ENV = "NG_EMBEDDER_ALLOW_EXTERNAL_MODEL"
MODES = ("off", "openrouter")
LABEL = "embeddings"

DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1"
DEFAULT_PROVIDER = "deepinfra"
PRIVATE_PROVIDERS = ("deepinfra", "parasail")
DEFAULT_CONCURRENCY = 16
DEFAULT_RETRIES = 5
DEFAULT_TIMEOUT_S = 60.0
BATCH = 256

#: The local model's Hugging Face name, and how OpenRouter's catalogue spells the same model.
REMOTE_MODELS = {"BAAI/bge-m3": "baai/bge-m3"}

Post = Callable[[str, dict, Dict[str, str], Optional[float]], dict]
_OPERATION_CHECK = ContextVar("embedding_operation_check", default=None)


@contextmanager
def embedding_operation(check):
    """Scope cancellation to one operation; shared HTTP workers receive its copied context."""
    token = _OPERATION_CHECK.set(check)
    try:
        yield
    finally:
        _OPERATION_CHECK.reset(token)


def _warn(message: str) -> None:
    print(f"[remote-embedder] {message}", file=sys.stderr)


def _unit(vector: np.ndarray) -> Optional[np.ndarray]:
    """The local embedder's normalization, exactly (`cognition.ng_embedder._unit`): float64, unit
    length, or None for a zero or non-finite norm."""
    v = np.asarray(vector, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    return (v / n) if (n > 0 and np.isfinite(n)) else None


def _post_json(url: str, body: dict, headers: Dict[str, str], timeout: Optional[float]) -> dict:
    from cognition.llm_transport import post_json
    return post_json(url, body, headers, timeout, label=LABEL, override_env=CONSENT_ENV)


_POOLS: Dict[int, ThreadPoolExecutor] = {}
_POOLS_LOCK = threading.Lock()


def _pool(concurrency: int) -> ThreadPoolExecutor:
    """Share the concurrency limit between callers using the same pool size."""
    with _POOLS_LOCK:
        pool = _POOLS.get(concurrency)
        if pool is None:
            pool = _POOLS[concurrency] = ThreadPoolExecutor(
                max_workers=concurrency, thread_name_prefix="remote-embed")
        return pool


class RemoteEmbedder:
    """A remote encoder with a tokenizer-only counter and shared bounded batch pool."""

    def __init__(self, counter, *, dim: int, url: str, headers: Dict[str, str], model: str,
                 provider: str, concurrency: int = DEFAULT_CONCURRENCY,
                 retries: int = DEFAULT_RETRIES,
                 timeout: Optional[float] = DEFAULT_TIMEOUT_S, post: Post = _post_json,
                 sleep=time.sleep, warn=_warn) -> None:
        self.counter, self.dim, self.url, self.headers = counter, int(dim), url, dict(headers)
        self.model, self.provider = model, provider.strip().lower()
        if self.provider not in PRIVATE_PROVIDERS:
            raise ValueError("BGE-M3 provider must be deepinfra or parasail")
        self.providers = (self.provider, *(p for p in PRIVATE_PROVIDERS if p != self.provider))
        self.concurrency = int(concurrency)
        self.retries, self.timeout = int(retries), timeout
        self.window = BATCH * self.concurrency
        self._post, self._sleep, self._warn = post, sleep, warn
        self._pool = _pool(self.concurrency)

    # -- what stays local --------------------------------------------------------------------
    @property
    def token_count_source(self) -> str:
        return self.counter.token_count_source

    def count_tokens(self, texts: List[str]) -> List[int]:
        return self.counter.count_tokens(texts)

    def embed(self, text: str) -> Optional[np.ndarray]:
        return self.embed_many([text])[0]

    def describe(self) -> dict:
        return {"mode": "openrouter", "model": self.model, "provider": self.provider,
                "providers": list(self.providers),
                "batch": BATCH, "concurrency": self.concurrency}

    # -- what goes remote --------------------------------------------------------------------
    def embed_many(self, texts: Sequence[str]) -> List[Optional[np.ndarray]]:
        texts = list(texts)
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        # Blank input has no semantic vector and requires neither inference nor egress.
        send = [i for i, t in enumerate(texts) if (t or "").strip()]
        batches = [send[s:s + BATCH] for s in range(0, len(send), BATCH)]
        outer_check = _OPERATION_CHECK.get()
        stopped = threading.Event()
        failures, futures = [], []
        failure_lock = threading.Lock()

        def check():
            with failure_lock:
                error = failures[0] if failures else None
            if error is not None:
                raise error
            if outer_check is not None:
                outer_check()
            if stopped.is_set():
                from concurrent.futures import CancelledError
                raise CancelledError("embedding batch stopped")

        def work(batch):
            try:
                check()
                return self._batch([texts[i] for i in batch], check=check, stopped=stopped)
            except BaseException as error:
                with failure_lock:
                    if not failures:
                        failures.append(error)
                stopped.set()
                raise

        try:
            for batch in batches:
                check()
                futures.append(self._pool.submit(copy_context().run, work, batch))
            for batch, future in zip(batches, futures):
                for i, v in zip(batch, future.result()):
                    out[i] = v
            check()
        finally:
            # Never leave inner HTTP work behind when its outer coordinator finishes.
            # Cancel queued siblings; a socket call already active drains before return.
            stopped.set()
            for future in futures:
                future.cancel()
            for future in futures:
                try:
                    future.result()
                except BaseException:
                    pass
        return out

    def _batch(self, texts: List[str], *, check=None, stopped=None) -> List[Optional[np.ndarray]]:
        from cognition.llm_transport import retrying
        def active():
            if check is not None:
                check()
        def request():
            active()
            return self._request(texts)
        def sleep(seconds):
            active()
            if self._sleep is time.sleep and check is not None:
                until = time.monotonic() + seconds
                while time.monotonic() < until:
                    stopped.wait(min(.05, max(0, until - time.monotonic())))
                    active()
            else:
                self._sleep(seconds)
                active()
        data = retrying(request, retries=self.retries, sleep=sleep,
                        label=LABEL)
        active()
        return self._vectors(data, len(texts))

    def _request(self, texts: List[str], *, timeout: Optional[float] = None) -> dict:
        from cognition.llm_transport.policy import private_provider_failover
        body = {"model": self.model, "input": texts,
                "provider": private_provider_failover(self.providers)}
        return self._post(self.url, body, self.headers, self.timeout if timeout is None else timeout)

    def _vectors(self, data, expected: int) -> List[Optional[np.ndarray]]:
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != expected:
            got = len(items) if isinstance(items, list) else "no"
            raise ValueError(f"expected {expected} embeddings, got {got}")
        ordered: List[Optional[np.ndarray]] = [None] * expected
        seen = [False] * expected
        for item in items:
            index = item.get("index") if isinstance(item, dict) else None
            if (not isinstance(index, int) or isinstance(index, bool)
                    or not 0 <= index < expected or seen[index]):
                raise ValueError("an embedding's index is missing, repeated or out of range")
            vector = np.asarray(item.get("embedding"), dtype=np.float64)
            if vector.shape != (self.dim,) or not np.isfinite(vector).all():
                raise ValueError(f"an embedding is not {self.dim} finite numbers")
            seen[index] = True
            ordered[index] = _unit(vector)
            if ordered[index] is None:
                raise ValueError("remote embedding has zero norm")
        return ordered


def _int(environ: Mapping[str, str], name: str, default: int, lo: int, hi: int) -> int:
    raw = (environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        _warn(f"{name}={raw!r} is not a whole number -- using {default}")
        return default
    if not lo <= value <= hi:
        _warn(f"{name}={raw!r} is outside {lo}..{hi} -- using {default}")
        return default
    return value


def wrap(embedder, fingerprint: dict, environ: Mapping[str, str] = os.environ, *,
         post: Post = _post_json, consent_env: str = CONSENT_ENV):
    """Resolve a strict remote BGE-M3 transport; offline non-BGE backends stay explicit.

    `consent_env` is the caller's own override and is checked again at the wire.
    Missing configuration is an error, never authorization to switch execution backend.
    """
    from cognition.llm_transport import MAX_RETRIES, auth_header, external_model_allowed, is_https
    bge = fingerprint.get("model") == "BAAI/bge-m3"
    mode = (environ.get(REMOTE_ENV) or ("openrouter" if bge else "off")).strip().lower()
    if mode == "off":
        if bge:
            raise ValueError("BGE-M3 requires remote OpenRouter embedding")
        return embedder
    if mode not in MODES:
        raise ValueError(f"{REMOTE_ENV}={mode!r} is not one of {'/'.join(MODES)}")
    model = REMOTE_MODELS.get(fingerprint.get("model"))
    if fingerprint.get("kind") not in ("bge-m3", "minilm", "sentence-transformer") or model is None:
        raise ValueError(f"{REMOTE_ENV}={mode} serves BAAI/bge-m3 only, and NG_EMBEDDER resolved "
                         f"{fingerprint.get('kind')!r} ({fingerprint.get('model')!r})")
    endpoint = (environ.get("NG_EMBEDDER_REMOTE_ENDPOINT") or DEFAULT_ENDPOINT).strip()
    if not is_https(endpoint):
        raise ValueError(f"NG_EMBEDDER_REMOTE_ENDPOINT must be https:// (got {endpoint!r}) -- the "
                         "bearer token would be sent in cleartext")
    key = (environ.get("NG_EMBEDDER_REMOTE_API_KEY") or environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise ValueError("remote BGE-M3 requires an OpenRouter embedding API key")
    if not external_model_allowed(override_env=consent_env):
        from cognition.llm_transport import ConsentError
        raise ConsentError("external embedding consent is required")
    provider = (environ.get("NG_EMBEDDER_REMOTE_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    return RemoteEmbedder(
        embedder, dim=int(fingerprint["dim"]), url=f"{endpoint.rstrip('/')}/embeddings",
        headers=auth_header(key, mode="bearer"), model=model, provider=provider,
        concurrency=_int(environ, "NG_EMBEDDER_REMOTE_CONCURRENCY", DEFAULT_CONCURRENCY, 1, 64),
        retries=_int(environ, "NG_EMBEDDER_REMOTE_RETRIES", DEFAULT_RETRIES, 0, MAX_RETRIES),
        timeout=float(_int(environ, "NG_EMBEDDER_REMOTE_TIMEOUT_S", int(DEFAULT_TIMEOUT_S), 1, 600)),
        post=post)


BGE_M3_FINGERPRINT = {"kind": "bge-m3", "model": "BAAI/bge-m3", "dim": 1024}


# Serialize tokenizer initialization and encoding across all counters.
_BGE_M3_LOCK = threading.Lock()
_BGE_M3_TOKENIZER = None


def _release_freed_memory() -> None:
    """Hand what the tokenizer load freed back to the OS, where the C library can be asked to.

    The load's Python objects are garbage the moment it returns, but glibc keeps the pages it
    grew the heap by; `malloc_trim` returns them. Elsewhere (musl, macOS) this does nothing."""
    import gc
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def _load_bge_m3_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models
    data = json.loads(Path(hf_hub_download(
        "BAAI/bge-m3", "tokenizer.json",
        revision="5617a9f61b028005a4858fdac845db406aefb181")).read_text())
    # Match the XLM-R fast tokenizer previously used by AutoTokenizer. The
    # model's legacy JSON omits its WhitespaceSplit wrapper and includes a
    # redundant space replacement; loading that JSON verbatim adds a token
    # for trailing whitespace. Keep the exact existing token-count geometry.
    normalizer = data["normalizer"]
    if normalizer["type"] == "Sequence":
        normalizer = normalizer["normalizers"][0]
    if normalizer["type"] != "Precompiled":
        raise ValueError("BGE-M3 tokenizer requires its precompiled normalizer")
    data["normalizer"] = normalizer
    data["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
        {"type": "WhitespaceSplit"},
        {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always",
         "split": True}]}
    tokenizer = Tokenizer.from_str(json.dumps(data))
    model = data["model"]
    if model["type"] != "Unigram":
        raise ValueError("BGE-M3 tokenizer requires its Unigram vocabulary")
    # Pass scores directly: the JSON parser otherwise rounds some float32
    # training scores by one float64 ULP compared with the existing fast tokenizer.
    tokenizer.model = models.Unigram(
        [(token, score) for token, score in model["vocab"]],
        unk_id=model["unk_id"], byte_fallback=model.get("byte_fallback", False))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


class BgeM3TokenCounter:
    """Tokenizer only: no SentenceTransformer, dimension probe or CPU inference weights."""
    token_count_source = "tokenizer:BAAI/bge-m3"

    def count_tokens(self, texts):
        global _BGE_M3_TOKENIZER
        with _BGE_M3_LOCK:
            if _BGE_M3_TOKENIZER is None:
                _BGE_M3_TOKENIZER = _load_bge_m3_tokenizer()
                _release_freed_memory()
            return [len(encoded.ids) for encoded in _BGE_M3_TOKENIZER.encode_batch(
                list(texts), add_special_tokens=False)]


def resolve_bge_m3(environ=os.environ, *, post=_post_json, consent_env=CONSENT_ENV):
    fingerprint = dict(BGE_M3_FINGERPRINT)
    return wrap(BgeM3TokenCounter(), fingerprint, environ, post=post,
                consent_env=consent_env), fingerprint
