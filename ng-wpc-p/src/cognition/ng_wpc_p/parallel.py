"""Bounded model fan-out with input ordering and the caller's trace/consent context."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from contextvars import copy_context
from typing import Callable, Optional, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class SynthesisCancelled(RuntimeError):
    """Only this request stopped; its process-wide limiter stays available."""


def check_cancelled(cancelled: Optional[Callable[[], bool]]) -> None:
    if cancelled is not None and cancelled():
        raise SynthesisCancelled("claims extraction cancelled")


def ordered_parallel(fn: Callable[[T, int], R], items: Sequence[T], concurrency: int, *,
                     on_result: Optional[Callable[[int, R], None]] = None,
                     cancelled: Optional[Callable[[], bool]] = None,
                     executor=None) -> list[R]:
    """Keep at most `concurrency` futures alive, including for very large documents.

    A failure stops submission and drains in-flight work before returning to the caller, so
    no worker can still write an artifact after the caller starts a retry. Results remain in
    input order; completion order never changes node IDs or grounding windows.
    An optional caller-owned executor shares worker threads across independent experiences;
    this function cancels its own queued work, but never closes that executor.
    """
    check_cancelled(cancelled)
    workers = max(1, min(concurrency, len(items)))
    if workers == 1:
        results = []
        for i, item in enumerate(items):
            check_cancelled(cancelled)
            result = fn(item, i)
            check_cancelled(cancelled)
            if on_result is not None:
                on_result(i, result)
            check_cancelled(cancelled)
            results.append(result)
        return results
    results: dict[int, R] = {}
    with (nullcontext(executor) if executor is not None else
          ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wpc-synthesis")) as pool:
        pending = {}
        next_index = 0
        try:
            while next_index < len(items) or pending:
                check_cancelled(cancelled)
                while next_index < len(items) and len(pending) < workers:
                    check_cancelled(cancelled)
                    i = next_index
                    pending[pool.submit(copy_context().run, fn, items[i], i)] = i
                    next_index += 1
                done, _ = wait(pending, timeout=0.1 if cancelled is not None else None,
                               return_when=FIRST_COMPLETED)
                # Check the whole completed batch before refilling the window. A failed call
                # must not be hidden behind a successful sibling that happened to finish first.
                completed = [(pending[future], future.result()) for future in done]
                for future in done:
                    pending.pop(future)
                # Callbacks run serially on the caller's thread. A blocked callback
                # applies backpressure before any replacement work is submitted.
                for i, result in completed:
                    check_cancelled(cancelled)
                    results[i] = result
                    if on_result is not None:
                        on_result(i, result)
                    check_cancelled(cancelled)
        except BaseException:
            for future in pending:
                future.cancel()
            # A caller-owned pool outlives this invocation. Drain these particular futures
            # before a retry can race their cache writes, just as an owned pool's exit does.
            wait(pending)
            raise
    return [results[i] for i in range(len(items))]
