"""A claims answer whose one claim never ends is stopped while it streams, and resampled.

Offline: every stream is a fake iterator of OpenRouter-shaped chunks. No network is touched."""
import json

import pytest

from cognition.llm_transport import TransportError
from cognition.ng_wpc_p import LlmSynthesizer
from cognition.ng_wpc_p.llm_synthesizer import DEFAULT_RUNAWAY_CHARS, _runaway_chars
from cognition.ng_wpc_p.segment import segment_events
from cognition.ng_wpc_p.stream_guard import RUNAWAY, LongStringScanner, read_guarded_stream

ENDPOINT = "https://openrouter.ai/api/v1"
GOOD = json.dumps({"claims": [{"text": "The build failed on the lint step of the release job.",
                               "class": "episodic", "source_seqs": [0]}], "dropped_as_noise": []})


def _unit():
    return segment_events([{"kind": "msg", "role": "user", "seq": 0, "text": "the build failed on lint"}])[0]


def _runaway_answer(chars=5000):
    return '{"claims":[{"text":"' + " ".join(f"aws_4_{i}" for i in range(chars // 8)) + '","class":"semantic"'


class FakeStream:
    """A `stream_json` stand-in: yields chunks of `content`, records how far it was read and
    whether it was closed (closing is what stops a real generation)."""

    def __init__(self, content, *, size=40, finish="stop", usage=None, provider="CoreWeave",
                 heartbeat=True):
        self.content, self.size, self.finish = content, size, finish
        self.usage = usage or {"prompt_tokens": 1500, "completion_tokens": 100}
        self.provider, self.heartbeat = provider, heartbeat
        self.sent = 0
        self.closed = False

    def __iter__(self):
        return self._gen()

    def _gen(self):
        try:
            if self.heartbeat:
                yield None
            for i in range(0, len(self.content), self.size):
                piece = self.content[i:i + self.size]
                self.sent += len(piece)
                yield {"id": "gen-1", "provider": self.provider, "model": "m",
                       "choices": [{"index": 0, "delta": {"content": piece}}]}
            yield {"id": "gen-1", "provider": self.provider,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": self.finish}]}
            yield {"id": "gen-1", "usage": self.usage, "choices": []}
        finally:
            self.closed = True


def _read(stream, limit):
    gen = iter(stream)
    return read_guarded_stream(gen, limit)


# --------------------------------------------------------------------------- the scanner
def test_a_short_string_never_trips_and_a_long_one_trips_just_past_the_limit():
    scanner = LongStringScanner(10)
    assert not scanner.feed('{"text":"0123456789","class":"semantic"}')
    assert scanner.longest == 10
    scanner = LongStringScanner(10)
    assert scanner.feed('{"text":"0123456789X')
    assert scanner.longest == 11


def test_an_escape_counts_once_and_an_escaped_quote_does_not_end_the_string():
    scanner = LongStringScanner(4)
    assert not scanner.feed(r'{"t":"a\"b\\"}')      # a " b \ -> four characters
    assert scanner.longest == 4
    assert LongStringScanner(3).feed(r'{"t":"a\"b\\"}')


def test_a_fragment_boundary_anywhere_gives_the_same_verdict():
    text = r'{"claims":[{"text":"' + "x" * 30 + r'\"q\"' + "y" * 30 + '"}]}'
    whole = LongStringScanner(50)
    tripped = whole.feed(text)
    split = LongStringScanner(50)
    tripped_split = any(split.feed(ch) for ch in text)      # stops at the trip, as a stream does
    assert tripped == tripped_split is True
    assert whole.longest == split.longest == 51


def test_keys_and_numbers_outside_strings_are_not_counted():
    scanner = LongStringScanner(5)
    assert not scanner.feed('{"seqs":[' + ",".join(str(i) for i in range(500)) + ']}')


def test_a_bare_run_of_numbers_outside_strings_is_measured_and_text_inside_is_not():
    scanner = LongStringScanner(10 ** 6)
    assert not scanner.feed('{"claims": [{"text": "1, 2, 3, 4", "source_seqs": [12, 13]}]}')
    assert scanner.longest_bare == 6, "'12, 13' is the longest; numbers inside a string do not count"
    assert not scanner.feed('{"dropped_as_noise": [' + ",".join(["9999"] * 400))


def test_whitespace_outside_strings_is_guarded_and_inside_is_not():
    scanner = LongStringScanner(10 ** 6, gap_limit=64)
    assert not scanner.feed('{\n  "claims": [\n    {"text": "' + " " * 500 + '"}')
    assert scanner.longest_gap == 5, "a newline and four spaces of indentation"
    assert scanner.feed(" \t" * 40)
    assert scanner.longest_gap == 65


# --------------------------------------------------------------------------- the stream reader
def test_a_finished_stream_assembles_the_non_streamed_shape():
    stream = FakeStream(GOOD, usage={"prompt_tokens": 1200, "completion_tokens": 40, "cost": 1e-5})
    response = _read(stream, 2000)
    assert response["choices"][0]["message"]["content"] == GOOD
    assert response["choices"][0]["finish_reason"] == "stop"
    assert response["provider"] == "CoreWeave" and response["id"] == "gen-1"
    assert response["usage"]["completion_tokens"] == 40
    assert response["stream_stats"]["stopped"] is False
    assert stream.closed


def test_a_runaway_is_stopped_early_and_the_stream_closed():
    runaway = _runaway_answer(20000)
    stream = FakeStream(runaway)
    response = _read(stream, 2000)
    assert response["choices"][0]["finish_reason"] == RUNAWAY
    assert response["stream_stats"]["stopped"] is True
    assert response["stream_stats"]["longest_string"] == 2001
    assert stream.sent < 2200 < len(runaway), "read only until the string passed the limit"
    assert stream.closed, "closing the stream is what stops the provider's generation"
    assert "usage" not in response, "a stopped stream never received its final usage"


def test_no_limit_reads_the_whole_answer():
    runaway = _runaway_answer(5000)
    response = _read(FakeStream(runaway, finish="length"), 0)
    assert response["choices"][0]["message"]["content"] == runaway
    assert response["choices"][0]["finish_reason"] == "length"


def test_an_in_band_error_raises_and_is_retryable_only_before_any_content():
    def erroring(content):
        def gen():
            if content:
                yield {"choices": [{"delta": {"content": content}}]}
            yield {"error": {"code": 429, "message": "throttled"}}
        return gen()
    with pytest.raises(TransportError) as before:
        read_guarded_stream(erroring(""), 2000)
    assert before.value.status == 429 and before.value.retryable
    with pytest.raises(TransportError) as after:
        read_guarded_stream(erroring('{"claims":['), 2000)
    assert not after.value.retryable


# --------------------------------------------------------------------------- the synthesizer
def _streams(*contents, finish="stop"):
    """A `_stream` seam that answers each guarded attempt with the next content."""
    seen, made = [], []

    def stream(url, body, headers, timeout):
        seen.append(body)
        s = FakeStream(contents[min(len(seen) - 1, len(contents) - 1)], finish=finish)
        made.append(s)
        return iter(s)
    return stream, seen, made


def _posts(*contents):
    seen = []

    def post(url, body, headers, timeout):
        seen.append(body)
        return {"choices": [{"message": {"content": contents[min(len(seen) - 1, len(contents) - 1)]},
                             "finish_reason": "stop"}]}
    return post, seen


def _synth(**kw):
    return LlmSynthesizer(endpoint=ENDPOINT, api_key="k", primary_retry_s=0, last_resort=(),
                          _sleep=lambda _s: None, **kw)


def test_a_runaway_is_resampled_with_the_repair_instruction_and_the_retry_is_guarded_too():
    stream, seen, made = _streams(_runaway_answer(20000), GOOD)
    post, posted = _posts(GOOD)
    result = _synth(_stream=stream, _post=post).synthesize(_unit())
    assert [c.text for c in result.claims] == ["The build failed on the lint step of the release job."]
    assert len(seen) == 2 and not posted, "both guarded attempts streamed; the last was not needed"
    assert all(body["stream"] is True for body in seen)
    assert "OUTPUT BUDGET REPAIR" not in seen[0]["messages"][0]["content"]
    assert "OUTPUT BUDGET REPAIR" in seen[1]["messages"][0]["content"]
    assert made[0].closed and made[0].sent < 2200


def test_the_last_attempt_is_never_guarded_so_the_worst_case_is_the_old_behaviour():
    long_but_finished = _runaway_answer(4000) + ',"source_seqs":[0]}],"dropped_as_noise":[]}'
    stream, seen, _ = _streams(_runaway_answer(20000))
    post, posted = _posts(long_but_finished)
    result = _synth(_stream=stream, _post=post, parse_retries=2).synthesize(_unit())
    assert len(seen) == 2 and len(posted) == 1, "two guarded attempts, then the unguarded last one"
    assert "stream" not in posted[0]
    assert len(result.claims) == 1 and len(result.claims[0].text) > 2000


def test_a_caller_that_replaced_only_post_keeps_its_transport():
    """Test stubs, harnesses and local stand-ins replace `_post`; the guard must not go around
    them through the real streaming transport."""
    post, posted = _posts(GOOD)
    _synth(_post=post).synthesize(_unit())
    assert len(posted) == 1 and "stream" not in posted[0]


def test_zero_turns_the_guard_off():
    stream, seen, _ = _streams(GOOD)
    post, posted = _posts(GOOD)
    _synth(_stream=stream, _post=post, runaway_chars=0).synthesize(_unit())
    assert not seen and len(posted) == 1


def test_no_parse_retries_means_no_guarded_attempt():
    stream, seen, _ = _streams(GOOD)
    post, posted = _posts(GOOD)
    _synth(_stream=stream, _post=post, parse_retries=0).synthesize(_unit())
    assert not seen and len(posted) == 1


def test_the_guard_defaults_on_for_turns_only():
    assert _synth().runaway_chars == DEFAULT_RUNAWAY_CHARS == 2000
    assert _synth(granularity="chunk").runaway_chars == 0
    assert _synth(granularity="unit").runaway_chars == 0
    assert _synth(granularity="chunk", runaway_chars=3000).runaway_chars == 3000


def test_the_streamed_attempt_keeps_primary_first_routing():
    stream, seen, _ = _streams(GOOD)
    LlmSynthesizer(endpoint=ENDPOINT, api_key="k", _stream=stream,
                   _sleep=lambda _s: None).synthesize(_unit())
    assert seen[0]["provider"]["only"] == ["coreweave"], "the pinned CoreWeave body is what streams"
    assert seen[0]["provider"]["zdr"] is True


def _schema_of(body):
    return body["response_format"]["json_schema"]["schema"]


@pytest.mark.parametrize("granularity,prompt_version", [("turn", "v5"), ("chunk", "doc-v5")])
def test_the_schema_allows_only_the_seqs_the_unit_shows(granularity, prompt_version):
    post, posted = _posts(GOOD)
    from cognition.ng_wpc_p.segment import ClaimUnit
    unit = ClaimUnit(kind="turn", events=[{"kind": "msg", "role": "user", "seq": 41, "text": "a"},
                                          {"kind": "msg", "role": "assistant", "seq": 42.0, "text": "b"}])
    _synth(_post=post, granularity=granularity, prompt_version=prompt_version).synthesize(unit)
    schema = _schema_of(posted[0])
    for array in (schema["properties"]["claims"]["items"]["properties"]["source_seqs"],
                  schema["properties"]["dropped_as_noise"]):
        assert array["items"] == {"type": "integer", "enum": [41, 42]} and array["maxItems"] == 2
    from cognition.ng_wpc_p.model_io import CLAIMS_SCHEMA
    assert "enum" not in CLAIMS_SCHEMA["properties"]["dropped_as_noise"]["items"], "never mutated"


def test_the_narrowing_defaults_on_for_turns_and_documents_and_can_be_turned_off():
    post, posted = _posts(GOOD)
    _synth(_post=post, seq_enum=False).synthesize(_unit())
    from cognition.ng_wpc_p.model_io import CLAIMS_SCHEMA
    assert _schema_of(posted[0]) == CLAIMS_SCHEMA
    assert _synth().seq_enum is True and _synth(granularity="chunk").seq_enum is True


@pytest.mark.parametrize("raw, expected", [(None, None), ("", None), ("on", True), ("off", False)])
def test_the_narrowing_setting(monkeypatch, raw, expected):
    from cognition.ng_wpc_p.llm_synthesizer import _seq_enum
    monkeypatch.delenv("WPC_P_LLM_SEQ_ENUM", raising=False)
    if raw is not None:
        monkeypatch.setenv("WPC_P_LLM_SEQ_ENUM", raw)
    assert _seq_enum(None) is expected


@pytest.mark.parametrize("raw, expected", [
    (None, None), ("", None), ("0", 0), ("2500", 2500), (" 800 ", 800),
    ("abc", None), ("50", None), ("-1", None), ("1000000", None)])
def test_the_setting_is_validated(monkeypatch, raw, expected):
    monkeypatch.delenv("WPC_P_LLM_RUNAWAY_CHARS", raising=False)
    if raw is not None:
        monkeypatch.setenv("WPC_P_LLM_RUNAWAY_CHARS", raw)
    assert _runaway_chars(None) == expected
