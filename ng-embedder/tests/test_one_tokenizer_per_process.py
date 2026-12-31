"""All BGE-M3 counters in a process share one tokenizer."""
import threading

import pytest

from cognition.ng_embedder import remote


class _Encoded:
    def __init__(self, text):
        self.ids = text.split()


class _FakeTokenizer:
    def __init__(self):
        self.inside, self.overlapped = 0, False

    def encode_batch(self, texts, add_special_tokens=False):
        self.inside += 1
        self.overlapped |= self.inside > 1
        threading.Event().wait(0.01)
        self.inside -= 1
        return [_Encoded(text) for text in texts]


@pytest.fixture
def loads(monkeypatch):
    made = []

    def load():
        made.append(_FakeTokenizer())
        return made[-1]

    monkeypatch.setattr(remote, "_load_bge_m3_tokenizer", load)
    monkeypatch.setattr(remote, "_BGE_M3_TOKENIZER", None)
    monkeypatch.setattr(remote, "_release_freed_memory", lambda: None)
    return made


def test_two_counters_load_one_tokenizer(loads):
    first, second = remote.BgeM3TokenCounter(), remote.BgeM3TokenCounter()
    assert first.count_tokens(["one two three"]) == [3]
    assert second.count_tokens(["four five", "six"]) == [2, 1]
    assert first.count_tokens(["seven"]) == [1]
    assert len(loads) == 1, "a second counter loaded a tokenizer of its own"


def test_the_two_composition_roots_share_it(loads, monkeypatch):
    """`resolve_bge_m3` is what each root calls: two embedders, two counters, one tokenizer."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-a-credential")
    monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")
    refuse = lambda *args, **kwargs: pytest.fail("counting tokens must not call the provider")
    managed, _ = remote.resolve_bge_m3(post=refuse)
    stateless, _ = remote.resolve_bge_m3(post=refuse)
    assert managed is not stateless and managed.counter is not stateless.counter
    managed.count_tokens(["a b"])
    stateless.count_tokens(["c d e"])
    assert len(loads) == 1


def test_counters_never_encode_on_it_at_once(loads):
    counters = [remote.BgeM3TokenCounter() for _ in range(4)]
    threads = [threading.Thread(target=counter.count_tokens, args=(["a b c"] * 3,)) for counter in counters for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(loads) == 1 and not loads[0].overlapped


def test_the_load_is_followed_by_one_release(monkeypatch, loads):
    released = []
    monkeypatch.setattr(remote, "_release_freed_memory", lambda: released.append(1))
    counter = remote.BgeM3TokenCounter()
    counter.count_tokens(["a"])
    counter.count_tokens(["b"])
    assert released == [1]
