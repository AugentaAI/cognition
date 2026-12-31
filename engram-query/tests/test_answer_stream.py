"""Test streaming responses with an offline model double."""
from __future__ import annotations

import random

import pytest

from cognition.engram_query import Delta, LlmAnswerer, Thinking
from cognition.engram_query.envelope import ContextEnvelope, EngramFields, ExperienceNodeFields
from cognition.engram_query.llm_answerer import _local_http_stream, resolve_answerer
from cognition.engram_query.verbatim import restore_identifiers
from cognition.llm_transport import DeadlineExceeded, TransportError

#: What the model's hidden reasoning says, so a leak is easy to see.
REASONING = "the matched node n1 scored 0.91, so cite e001"


def _envelope(text="drawing on panel-blue-left-01 behind the --dry-run flag"):
    engram = EngramFields(engram_id="e001", born_t="2026-01-01T00:00:00Z",
                          summary="the selected panel", memory_class="semantic",
                          changelog=[], strength_history=[], contradiction=False,
                          quality_verdict="good")
    node = ExperienceNodeFields(node_id="n1", text=text, timestamp="2026-01-01T00:00:00Z",
                                members=[], frame={}, metadata={})
    return ContextEnvelope(query="which panel was selected?", matched_node_id="n1",
                           match_score=0.9, engram=engram, experience_nodes=[node])


def _reasoning_chunk(text=REASONING):
    return {"choices": [{"delta": {"content": "", "role": "assistant", "reasoning": text,
                                   "reasoning_details": [{"type": "reasoning.text",
                                                          "text": text, "index": 0}]},
                         "finish_reason": None}]}


def _content_chunk(text):
    return {"choices": [{"delta": {"content": text, "role": "assistant"},
                         "finish_reason": None}]}


def _completion(*parts, reasoning=2):
    chunks = [None]                                  # a `: OPENROUTER PROCESSING` heartbeat
    chunks += [_reasoning_chunk() for _ in range(reasoning)]
    chunks += [_content_chunk(p) for p in parts]
    chunks.append({"choices": [{"delta": {"content": "", "reasoning": None},
                                "finish_reason": "stop"}]})
    chunks.append({"choices": [], "usage": {"completion_tokens": 9, "reasoning_tokens": 7}})
    return chunks


class _Stream:
    """A `_stream` seam playing scripted attempts; records each call and each close."""

    def __init__(self, *attempts):
        self.attempts = list(attempts)
        self.calls = []
        self.closed = 0

    def __call__(self, url, body, headers, timeout):
        self.calls.append({"url": url, "body": body, "timeout": timeout})
        script = self.attempts.pop(0)

        def generate():
            try:
                for item in script:
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                self.closed += 1

        return generate()


def _answerer(stream=None, post=None, **kwargs):
    return LlmAnswerer(endpoint="https://openrouter.ai/api/v1", api_key="k",
                       _stream=stream or _Stream(_completion("ok")),
                       _post=post or (lambda *a: {}), _sleep=lambda _s: None, **kwargs)


def _events(answerer, envelope=None, **kwargs):
    envelope = envelope or _envelope()
    return list(answerer.answer_stream(envelope.query, envelope, **kwargs))


def _text(events):
    return "".join(e.text for e in events if isinstance(e, Delta))


def test_thinking_comes_first_and_carries_no_reasoning_text():
    stream = _Stream(_completion("Drawing runs ", "on the panel."))
    events = _events(_answerer(stream))
    assert events[0] == Thinking()
    assert sum(isinstance(e, Thinking) for e in events) == 1
    assert all(isinstance(e, Delta) for e in events[1:])
    assert REASONING not in repr(events) and "n1" not in _text(events)
    assert _text(events) == "Drawing runs on the panel."


def test_an_empty_content_field_on_a_reasoning_chunk_is_not_answer_text():
    events = _events(_answerer(_Stream(_completion("done", reasoning=3))))
    assert events == [Thinking(), Delta("done")]


def test_the_request_is_answers_request_plus_stream_true():
    posted = {}

    def post(url, body, headers, timeout):
        posted.update(body)
        return {"choices": [{"message": {"content": "ok"}}]}

    stream = _Stream(_completion("ok"))
    answerer = _answerer(stream, post)
    envelope = _envelope()
    answerer.answer(envelope.query, envelope)
    _events(answerer, envelope)
    streamed = stream.calls[0]["body"]
    assert streamed.pop("stream") is True
    assert streamed == posted
    assert stream.calls[0]["url"].endswith("/chat/completions")


@pytest.mark.parametrize("seed", range(40))
def test_the_joined_stream_is_exactly_what_answer_returns(seed):
    """Identifier restoration and the strip, under arbitrary chunking -- including a
    dash-joined identifier split across chunks and a prose dash that must stay."""
    rng = random.Random(seed)
    full = ("  \n Drawing on panel‑blue‑left‑01, wrapped up — "
            "test finished; pass ‑‑dry‑run first.\n\nThen panel‑based "
            "checks run.  \n")
    cuts = sorted(rng.sample(range(1, len(full)), rng.randint(1, 25)))
    parts = [full[a:b] for a, b in zip([0] + cuts, cuts + [len(full)])]

    answerer = _answerer(_Stream(_completion(*parts)),
                         post=lambda *a: {"choices": [{"message": {"content": full}}]})
    envelope = _envelope()
    whole = answerer.answer(envelope.query, envelope)
    assert _text(_events(answerer, envelope)) == whole
    assert "panel-blue-left-01" in whole and "--dry-run" in whole
    assert "— test" in whole                     # a prose dash nothing spells is left alone


def test_text_is_released_as_it_arrives_not_held_to_the_end():
    events = _events(_answerer(_Stream(_completion("Drawing ", "runs ", "on ", "panel."))))
    assert [e.text for e in events if isinstance(e, Delta)] == ["Drawing", " runs", " on",
                                                                 " panel."]


def test_a_retryable_failure_opening_the_stream_is_retried():
    stream = _Stream([TransportError("429", status=429, retryable=True)], _completion("ok"))
    assert _text(_events(_answerer(stream))) == "ok"
    assert len(stream.calls) == 2


def test_a_retryable_in_band_error_before_any_event_is_retried():
    stream = _Stream([None, {"error": {"code": 502, "message": "Provider returned error"}}],
                     _completion("ok"))
    assert _text(_events(_answerer(stream))) == "ok"
    assert len(stream.calls) == 2


def test_nothing_is_retried_once_an_event_has_been_sent():
    """A silent restart would send the reader text it already has."""
    stream = _Stream([_reasoning_chunk(), _content_chunk("Drawing runs "),
                      _content_chunk("on"), TransportError("reset", retryable=True)],
                     _completion("never reached"))
    events = []
    with pytest.raises(TransportError):
        for event in _answerer(stream).answer_stream("q", _envelope()):
            events.append(event)
    assert events == [Thinking(), Delta("Drawing runs")]
    assert len(stream.calls) == 1


def test_a_mid_stream_in_band_error_raises_with_the_providers_reason_kept_off_the_message():
    stream = _Stream([_content_chunk("Drawing "),
                      {"error": {"code": 502, "message": "upstream gave up"},
                       "choices": [{"delta": {"content": ""}, "finish_reason": "error"}]}])
    with pytest.raises(TransportError) as caught:
        _events(_answerer(stream))
    assert caught.value.provider_message == "upstream gave up"
    assert "upstream gave up" not in str(caught.value)
    assert not caught.value.retryable


@pytest.mark.parametrize("script", [
    [None, _reasoning_chunk()],                                   # reasoned, then nothing
    _completion("  \n ", reasoning=1),                           # whitespace only
    [None, None],                                                 # heartbeats only
])
def test_an_answer_with_no_text_is_an_error_never_an_empty_answer(script):
    with pytest.raises(TransportError, match="empty chat/completions"):
        _events(_answerer(_Stream(script)))


def test_a_spent_budget_mid_stream_stops_the_answer():
    now = [0.0]

    class Clock:
        def __call__(self):
            now[0] += 1.0                      # one second per look
            return now[0]

    answerer = _answerer(_Stream(_completion(*[f"word{i} " for i in range(30)])),
                         _clock=Clock(), min_attempt_seconds=0.0)
    events = []
    with pytest.raises(DeadlineExceeded):
        for event in answerer.answer_stream("q", _envelope(), budget_seconds=10):
            events.append(event)
    assert 0 < len(events) < 30


def test_closing_the_stream_closes_the_provider_stream():
    stream = _Stream(_completion(*[f"word{i} " for i in range(30)]))
    events = _answerer(stream).answer_stream("q", _envelope())
    next(events)
    next(events)
    events.close()
    assert stream.closed == 1


def test_a_provider_that_answers_whole_still_streams_one_delta():
    """Providers may send one JSON message instead of a stream of deltas."""
    stream = _Stream([{"choices": [{"message": {"content": " whole answer "}}]}])
    assert _events(_answerer(stream)) == [Delta("whole answer")]


def test_a_local_only_answerer_streams_through_the_local_seam(monkeypatch):
    monkeypatch.setenv("EIQP_LLM_ENDPOINT", "http://example-model:8080/api/v1")
    answerer = resolve_answerer({"local_only": True})
    assert answerer._stream is _local_http_stream


def test_restoration_matches_the_whole_answer_restored_at_once():
    """The property `_StreamRestorer` rests on, stated against `restore_identifiers` itself."""
    answerer, envelope = _answerer(), _envelope()
    shown = "\n".join(str(m.get("content", "")) for m in answerer.render(envelope.query, envelope)
                      if m.get("role") != "system")
    full = "use ‑‑dry‑run on panel‑blue‑left‑01 now"
    expected = restore_identifiers(full, shown)
    assert expected == "use --dry-run on panel-blue-left-01 now"
    for size in range(1, len(full) + 1):
        parts = [full[i:i + size] for i in range(0, len(full), size)]
        assert _text(_events(_answerer(_Stream(_completion(*parts))), envelope)) == expected


_ALPHABET = ["panel", "blue", "01", "api", "v2", "部署", "ステージング", "。", "、", "，", ",", ".",
             ";", "(", ")", "-", "‑", "—", "−", " ", "  ", "\n", "\t", "　",
             " ", "\r\n", "--", "‑‑"]


@pytest.mark.parametrize("seed", range(300))
def test_the_joined_stream_is_answer_for_any_text_and_any_chunking(seed):
    rng = random.Random(seed)
    full = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(1, 60)))
    if not full.strip():
        full += "x"
    cuts = sorted(rng.sample(range(1, len(full)), min(len(full) - 1, rng.randint(0, 30)))) if len(full) > 1 else []
    parts = [full[a:b] for a, b in zip([0] + cuts, cuts + [len(full)])]
    envelope = _envelope("panel-blue-01 runs api-v2 and --dry-run; 部署-ステージング")
    answerer = _answerer(_Stream(_completion(*parts)),
                         post=lambda *a: {"choices": [{"message": {"content": full}}]})
    assert _text(_events(answerer, envelope)) == answerer.answer(envelope.query, envelope)


def test_text_without_spaces_is_released_at_its_punctuation():
    """A language written without spaces must not be held to the end of the answer."""
    parts = ["ステージングは", "部署で動く。", "本番は", "承認で出す。", "以上"]
    events = _events(_answerer(_Stream(_completion(*parts))))
    deltas = [e.text for e in events if isinstance(e, Delta)]
    assert deltas == ["ステージングは部署で動く。", "本番は承認で出す。", "以上"]


def test_a_long_answer_arriving_a_character_at_a_time_costs_linear_work():
    import time as _time

    full = "x" * 20_000                     # no boundary at all until the end
    started = _time.perf_counter()
    events = _events(_answerer(_Stream(_completion(*full))))
    assert _text(events) == full
    assert _time.perf_counter() - started < 2.0


def test_a_reader_who_leaves_while_the_model_reasons_ends_the_stream():
    """Reasoning yields nothing, so a consumer on another thread could never close the generator
    between events; `cancelled` is asked at every chunk instead."""
    pulled = []

    def stream(url, body, headers, timeout):
        def endless():
            try:
                while True:
                    pulled.append(1)
                    yield _reasoning_chunk()
            finally:
                pulled.append("closed")
        return endless()

    answerer = _answerer(stream)
    gone = {"now": False}
    events = answerer.answer_stream("q", _envelope(), cancelled=lambda: gone["now"])
    assert next(events) == Thinking()
    for _ in range(5):
        pulled.append("tick")
    gone["now"] = True
    assert list(events) == []
    assert pulled[-1] == "closed"
    assert pulled.count(1) < 10


def test_a_reader_gone_before_the_first_attempt_opens_no_stream():
    stream = _Stream(_completion("never"))
    assert list(_answerer(stream).answer_stream("q", _envelope(), cancelled=lambda: True)) == []
    assert stream.calls == []


def test_a_reader_gone_during_a_retry_backoff_starts_no_second_attempt():
    import time as _time

    stream = _Stream([TransportError("429", status=429, retryable=True)], _completion("ok"))
    answerer = LlmAnswerer(endpoint="https://openrouter.ai/api/v1", api_key="k", _stream=stream,
                           _post=lambda *a: {})            # the real, interruptible backoff
    started = _time.monotonic()
    assert list(answerer.answer_stream("q", _envelope(),
                                       cancelled=lambda: len(stream.calls) >= 1)) == []
    assert len(stream.calls) == 1
    assert _time.monotonic() - started < 0.5
