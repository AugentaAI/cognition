"""Content-free extraction observations; the service owns the telemetry backend."""
from contextlib import contextmanager
from contextvars import ContextVar

_FORMATION = ContextVar("wpc_extraction_formation", default="unit")
_OBSERVER = None


def set_extraction_observer(observer):
    """Install a process-wide sink accepting only scalar operational measurements."""
    global _OBSERVER
    _OBSERVER = observer


@contextmanager
def extraction_formation(name):
    token = _FORMATION.set(name)
    try:
        yield
    finally:
        _FORMATION.reset(token)


def observe_extraction(input_tokens, claims, seconds, failure_code):
    if _OBSERVER is not None:
        try:
            _OBSERVER(_FORMATION.get(), input_tokens, claims, seconds, failure_code)
        except Exception:
            pass  # Operational export cannot change extraction's result.
