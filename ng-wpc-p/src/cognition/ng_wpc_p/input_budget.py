"""Prompt measurements: a telemetry estimate and a conservative context bound."""
import math

INPUT_BUDGET_VERSION = "bytes1"


def prompt_token_bound(messages: list[dict], source_seqs=()) -> int:
    """Bound byte-tokenized input without guessing a prose characters/token ratio.

    Nemotron's byte-level tokenizer cannot emit more content tokens than UTF-8
    bytes. Count bytes even for dense code, identifiers and non-Latin input, then
    reserve framing, the fixed claims schema and the output-repair instruction.
    Seq enums occur twice in that schema. This deliberately overestimates prose;
    it is a planning bound, never provider-reported token usage.
    """
    content = sum(len(message["content"].encode("utf-8")) for message in messages)
    enums = 2 * sum(len(str(seq).encode("utf-8")) + 2 for seq in set(source_seqs))
    return content + enums + 2048 + 64 * len(messages)


def estimate_prompt_tokens(messages: list[dict]) -> int:
    # Match document sizing's 3.5 characters/token, with headroom for tokenization
    # differences and the chat envelope. The provider remains authoritative.
    return math.ceil(sum(len(message["content"]) for message in messages) / 3.5 * 1.10) + 12
