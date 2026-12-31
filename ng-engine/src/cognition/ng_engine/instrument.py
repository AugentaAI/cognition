"""Formation-cost instrumentation: per-stage wall time, structural counters, peak RSS.

DESIGN CONSTRAINTS

  Off by default, and free when off. `replay` is the hot path; a profiler that costs
  anything when nobody asked for it would corrupt the very numbers it exists to report.
  When no profiler is active, `stage()` returns a shared do-nothing object and `note()`
  returns immediately -- no allocation, no clock read, no dict writes.

  Additive only. Nothing here changes NG state, and nothing NG computes depends on whether
  profiling is on. A profiled replay and an unprofiled replay produce the same state.

  The profiler is module-global. Concurrent profiled folds in one process interleave
  their measurements. Use a separate process for each profiled fold.

USAGE

    from cognition.ng_engine.instrument import profile

    with profile() as prof:
        state = replay(nodes, acts, t_now, cfg)
    prof.record_state(state)
    report = prof.report()

`report()` returns a plain JSON-able dict: `{"stages": {...}, "counters": {...},
"peak_rss_bytes": ..., "peak_rss_baseline_bytes": ..., "peak_rss_delta_bytes": ...,
"summed_stage_seconds": ...}`. Read `peak_rss_bytes`'s docstring before fitting anything to
the RSS figures -- they are process-wide and monotone, which is a trap.
"""
from __future__ import annotations

import platform
import resource
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional


class _NullStage:
    """The shared no-op returned by `stage()` when profiling is off."""

    __slots__ = ()

    def __enter__(self) -> "_NullStage":
        return self

    def __exit__(self, *exc) -> bool:
        return False


_NULL_STAGE = _NullStage()


def peak_rss_bytes() -> int:
    """Peak resident set size of this PROCESS, in BYTES.

    `ru_maxrss`'s unit is platform-dependent and getting it wrong is a silent 1024x error in
    a reported memory figure: macOS/Darwin reports bytes, Linux reports kibibytes.

    TWO PROPERTIES THAT MAKE THIS EASY TO MISREAD, and the reason `report()` also emits a
    baseline and a delta:

      * It is process-wide. For small folds the interpreter and imported libraries
        can account for most of the measured memory.
      * It is a monotone high-water MARK, never a current reading. It cannot go down, so once
        one fold peaks, every later measurement in the same process inherits that peak. A
        sweep that folds several sizes in one process therefore reports a series in which each
        row carries the maximum of all the rows before it.

    Fitting an exponent to the absolute series measures the offset as much as the growth. Fit
    `peak_rss_delta_bytes` instead, and for a clean per-size figure fold each size in a fresh
    process.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw) if platform.system() == "Darwin" else int(raw) * 1024


class _Timer:
    __slots__ = ("_prof", "_name", "_t0")

    def __init__(self, prof: "Profiler", name: str):
        self._prof = prof
        self._name = name

    def __enter__(self) -> "_Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> bool:
        self._prof._add(self._name, time.perf_counter() - self._t0)
        return False


class Profiler:
    """Accumulates per-stage wall time and counters for one fold."""

    def __init__(self) -> None:
        self._seconds: Dict[str, float] = {}
        self._calls: Dict[str, int] = {}
        self.counters: Dict[str, float] = {}
        # The process's peak RSS as of this profiler's construction -- i.e. before the block
        # `profile()` wraps has run. `report()` subtracts it so a caller can read what THIS
        # fold added on top of the interpreter, the numeric stack, and any earlier fold's
        # high-water mark. See `peak_rss_bytes`.
        self.rss_baseline_bytes: int = peak_rss_bytes()

    # -------------------------------------------------------------- collection
    def _add(self, name: str, dt: float) -> None:
        self._seconds[name] = self._seconds.get(name, 0.0) + dt
        self._calls[name] = self._calls.get(name, 0) + 1

    def stage(self, name: str) -> _Timer:
        return _Timer(self, name)

    def note(self, key: str, value: float = 1.0) -> None:
        """Accumulate a counter (`+= value`)."""
        self.counters[key] = self.counters.get(key, 0.0) + value

    def set(self, key: str, value: float) -> None:
        """Set a counter to an absolute value (last write wins)."""
        self.counters[key] = value

    def record_state(self, state) -> None:
        """Record the structural counters of a folded state.

        Read from the state rather than tracked incrementally so these are the values that
        actually held at the end of the fold, not a running total that a forgetting sweep
        may have invalidated.
        """
        emb = getattr(state, "emb", None)
        mset = getattr(state, "mset", None)
        ledger = getattr(state, "ledger", None)
        living = len(ledger.living()) if ledger is not None else 0
        ever = len(getattr(ledger, "engrams", {}) or {}) if ledger is not None else 0
        self.set("N_active", float(getattr(state, "n_active", 0)))
        self.set("N_cold", float(len(getattr(state, "cold", ()) or ())))
        self.set("D_embedding_dim", float(emb.shape[1]) if emb is not None and emb.ndim == 2 else 0.0)
        self.set("E_bonds", float(len(getattr(state, "bonds", ()) or ())))
        self.set("C_epochs", float(getattr(state, "epochs", 0)))
        self.set("M_membranes", float(len(mset.membranes)) if mset is not None else 0.0)
        self.set("R_engrams_living", float(living))
        self.set("R_engrams_ever", float(ever))
        self.set("aliases_droplets", float(len(getattr(state, "alias", {}) or {})))

    # -------------------------------------------------------------- output
    def report(self) -> Dict:
        total = sum(self._seconds.values())
        stages = {
            name: {
                "seconds": round(secs, 6),
                "calls": self._calls.get(name, 0),
                # Share of SUMMED stage time, not of wall clock: nested stages
                # (`consolidate` and `consolidate.membranes`) both count, so these
                # deliberately do not sum to 1 across levels.
                "share_of_stage_time": round(secs / total, 4) if total else None,
            }
            for name, secs in sorted(self._seconds.items(), key=lambda kv: -kv[1])
        }
        peak = peak_rss_bytes()
        return {
            "stages": stages,
            "counters": {k: (int(v) if float(v).is_integer() else round(v, 6))
                         for k, v in sorted(self.counters.items())},
            # Absolute process high-water mark: what the machine actually had to hold, and the
            # right number for a capacity question. NOT the right number to fit a growth
            # exponent to -- it embeds the baseline below plus any earlier fold's peak.
            "peak_rss_bytes": peak,
            # The same reading taken before this profiler's block ran, and their difference:
            # what this fold added. `delta` is 0 when an earlier fold in the same process
            # already peaked higher -- which is information, not a bug: it means this fold's
            # own footprint is unmeasurable from this process and needs a fresh one.
            "peak_rss_baseline_bytes": self.rss_baseline_bytes,
            "peak_rss_delta_bytes": max(0, peak - self.rss_baseline_bytes),
            "summed_stage_seconds": round(total, 6),
        }


# The active profiler. `None` -- the default -- means every hook below short-circuits.
_ACTIVE: Optional[Profiler] = None


def active() -> Optional[Profiler]:
    return _ACTIVE


def stage(name: str):
    """Time a stage, or do nothing at all if profiling is off."""
    p = _ACTIVE
    return p.stage(name) if p is not None else _NULL_STAGE


def note(key: str, value: float = 1.0) -> None:
    """Accumulate a counter, or do nothing at all if profiling is off."""
    p = _ACTIVE
    if p is not None:
        p.note(key, value)


@contextmanager
def profile() -> Iterator[Profiler]:
    """Activate a fresh `Profiler` for the duration of the block.

    Restores the previous profiler on exit (including on exception), so a nested `profile()`
    cannot strand the module in a profiling state.
    """
    global _ACTIVE
    prev = _ACTIVE
    prof = Profiler()
    _ACTIVE = prof
    try:
        yield prof
    finally:
        _ACTIVE = prev
