"""Versioned prompt registry for the engram-prose layer.

Each template has a version so summaries can be reproduced. The prose layer runs
after the digest is computed and leaves the snapshot unchanged (`test_ng_llm.py`).

v1 -- the original one-line prompt, written for a 3B SLM: bare text bullets, "add no new facts
       and name no individuals", free prose out.
v4 -- v3 minus `prospective`, with the statement given room (<=3 sentences / 120 words) and told
       to cover what the cluster is ABOUT. Two fields with different grounding -- one attested,
       one unattestable -- asked the reader to hold a distinction the format did not explain.
s1 -- v4's rules as a SYSTEM message for a summarization model (ScaleDown), the member claims
       as the user message, plain prose back. Chosen by the model, not by a setting.
v2 -- written for a frontier model with a large context window. Three differences that matter:
       * It is handed the ENGINE'S OWN ANALYSIS (class, span, core node, per-note class/tool/
         terminal_state, and any detected contradiction) instead of an unordered bag of
         sentences. v1 discarded all of it at the `_prose_context` boundary and then asked the
         model to re-derive it.
       * It NAMES subjects instead of suppressing them. v1's "name no individuals" is right for
         an abstract semantic engram and wrong for a procedural one: it strips the tool, the
         file, and the error -- exactly what makes a procedural memory usable.
       * Structured output: insight + prospective + confidence, so an open loop is recoverable
         and a weak synthesis is filterable rather than indistinguishable from a strong one.
"""
from __future__ import annotations

#: The original. Kept resolvable: engrams rendered under it are reproducible, and it remains the
#: better prompt for a small model (it asks for less).
PROSE_V1 = (
    "Write ONE impersonal {cls} statement capturing what these related notes share. "
    "Use only the notes; add no new facts and name no individuals.\n\n"
    "{bullets}\n\nStatement:"
)

PROSE_V2 = """\
You are consolidating a cluster of related experience notes from an AI agent's work into one
durable memory. You are given the engine's own structural analysis -- use it as context; do not
re-derive it, and never quote it into the text.

ENGRAM
{engram_block}

NOTES (core first, then chronological -- [class | tool | terminal_state] time -- text)
{bullets}

Return exactly one valid JSON object, with no Markdown fencing or additional commentary:

{{
  "insight": "<one crystallized, self-contained statement>",
  "prospective": "<one conditional open loop, or null>",
  "confidence": "high | medium | low"
}}

## INSIGHT

Write the insight according to the assigned class:

- `semantic`: State the general fact established by the notes.
- `procedural`: Use the form: "In <situation>, <action> produced <outcome>." Name the relevant
  tool, file, service, repository, or command. When the notes contain both a failure and its
  resolution, prefer: "<attempt> failed with <error>; <fix> resolved it." Use `terminal_state`
  to distinguish attempts from outcomes.
- `episodic`: State what happened in chronological order, using the timestamps, and include the
  final outcome.
- `prospective`: State the concrete intent, commitment, or unresolved objective established by
  the notes.

Rules:

- Write exactly one sentence containing fewer than 60 words.
- Make it understandable without access to the original notes.
- Name the specific repository, file, tool, service, issue, PR, or command when provided.
- Preserve identifiers, paths, commands, and error messages accurately.
- Use only information explicitly supported by the notes.
- Prefer specific evidence over broad generalization.
- Weight the core note and high-salience notes; a single outlier is not the theme.
- Do not combine unrelated facts merely because they appear in the same cluster. If the notes
  share no genuine theme, state only what the core note establishes and set confidence to `low`.
- Do not use the words "semantic," "procedural," "episodic," or "prospective" inside the insight.
- If the notes conflict -- or a CONFLICT was reported above -- express only the conclusion
  supported by the clearest or latest resolved evidence, and lower the confidence. Do not invent
  a reconciliation, and do not silently pick a side without lowering confidence.

## PROSPECTIVE

Set `prospective` only when the notes contain a genuine unresolved thread: an unfinished task, a
deferred decision, a stated future intention, or a failure with no documented resolution
(`terminal_state` will show this).

Use this form: "<trigger condition> -> <what should happen next>"

Rules:

- The trigger and the next action must both be grounded in the notes.
- Do not infer or recommend a speculative next step.
- Do not restate work that the notes show as completed.
- If all threads are resolved, return `null`.

## CONFIDENCE

- `high`: The notes explicitly and consistently establish the insight and outcome.
- `medium`: The insight is supported, but some details are incomplete or implicit.
- `low`: The notes are ambiguous, contradictory, or share no clear theme, but still support the
  stated insight.
"""

#: v3 = v2 + TIME. Identical envelope and rules; what changes is that the engram's own temporal
#: attributes now reach the prompt and the instructions say what to do with them.
PROSE_V3 = """\
You are consolidating a cluster of related experience notes from an AI agent's work into one
durable memory. You are given the engine's own structural and temporal analysis -- use it as
context; do not re-derive it, and never quote it into the text.

ENGRAM
{engram_block}

NOTES (core first (*), then chronological -- [class | tool | terminal_state] timestamp (+elapsed
since the first note) -- text)
{bullets}

Return exactly one valid JSON object, with no Markdown fencing or additional commentary:

{{
  "insight": "<one crystallized, self-contained statement>",
  "prospective": "<one conditional open loop, or null>",
  "confidence": "high | medium | low"
}}

## INSIGHT

Write the insight according to the assigned class:

- `semantic`: State the general fact established by the notes. Time is usually irrelevant here --
  include it only if the fact is explicitly bounded to a period.
- `procedural`: Use the form: "In <situation>, <action> produced <outcome>." Name the relevant
  tool, file, service, repository, or command. When the notes contain both a failure and its
  resolution, prefer: "<attempt> failed with <error>; <fix> resolved it." Use `terminal_state` to
  distinguish attempts from outcomes, and the elapsed offsets to distinguish an immediate fix from
  one that took days.
- `episodic`: State what happened in chronological order and include the final outcome. Anchor it
  in real time: use the member span, and where the sequence matters say how long it took rather
  than listing raw stamps.
- `prospective`: State the concrete intent, commitment, or unresolved objective established by
  the notes, and how long it has been open where the notes support that.

Rules:

- Write exactly one sentence containing fewer than 60 words.
- Make it understandable without access to the original notes.
- Name the specific repository, file, tool, service, issue, PR, or command when provided.
- Preserve identifiers, paths, commands, and error messages accurately.
- Use only information explicitly supported by the notes.
- Prefer specific evidence over broad generalization.
- Weight the core note and high-salience notes; a single outlier is not the theme.
- Do not combine unrelated facts merely because they appear in the same cluster. If the notes
  share no genuine theme, state only what the core note establishes and set confidence to `low`.
- Do not use the words "semantic," "procedural," "episodic," or "prospective" inside the insight.
- If the notes conflict -- or a CONFLICT was reported above -- express only the conclusion
  supported by the clearest or latest resolved evidence, and lower the confidence. Do not invent
  a reconciliation, and do not silently pick a side without lowering confidence.

## TIME

The ENGRAM block gives `born`, the `member span` with its duration, and how often this memory was
`reinforced`. Each note carries its own timestamp and an elapsed offset from the first note.

- Use the given values. Do not compute your own dates, and do not restate a raw timestamp when an
  elapsed duration says it better.
- Where two notes are causally linked, the gap between them is evidence: an error fixed 4 minutes
  later and one fixed 6 days later are different memories.
- Never describe time relative to "now" -- you do not know when this is being read. Say "over 12
  days" or "within the same hour", never "recently" or "two weeks ago".
- A span of `single point in time` means every note shares one timestamp; say nothing about
  duration in that case.
- If a note's timestamp is missing or its offset is absent, do not guess its position.

## PROSPECTIVE

Set `prospective` only when the notes contain a genuine unresolved thread: an unfinished task, a
deferred decision, a stated future intention, or a failure with no documented resolution
(`terminal_state` will show this).

Use this form: "<trigger condition> -> <what should happen next>"

Rules:

- The trigger and the next action must both be grounded in the notes.
- Do not infer or recommend a speculative next step.
- Do not restate work that the notes show as completed.
- If all threads are resolved, return `null`.

## CONFIDENCE

- `high`: The notes explicitly and consistently establish the insight and outcome.
- `medium`: The insight is supported, but some details are incomplete or implicit.
- `low`: The notes are ambiguous, contradictory, or share no clear theme, but still support the
  stated insight.
"""

#: v4 = v3 minus `prospective`, with the statement given room to be a statement.
#:
#: WHY THE FIELD WENT. `prospective` was a second, differently-grounded thing sitting beside the
#: memory: the insight is attested against member text, while an open loop states what has NOT
#: happened and therefore cannot be attested at all. Presenting them together asked every reader to
#: hold that distinction in their head, and a "-> what should happen next" line reads as a
#: commitment the system is making. That is a confusing thing to put in front of someone. If a
#: thread being unresolved matters, it is a FACT ABOUT THE NOTES and belongs in the statement.
#:
#: In exchange the statement gets room: v3 capped it at one sentence under 60 words, which was
#: sized for a field competing with two others. One thing, said properly, beats three fields.
PROSE_V4 = """\
You are consolidating a cluster of related experience notes from an AI agent's work into one
durable memory. You are given the engine's own structural and temporal analysis -- use it as
context; do not re-derive it, and never quote it into the text.

ENGRAM
{engram_block}

NOTES (core first (*), then chronological -- [class | tool | terminal_state] timestamp (+elapsed
since the first note) -- text)
{bullets}

Return exactly one valid JSON object, with no Markdown fencing or additional commentary:

{{
  "insight": "<the consolidated memory>",
  "confidence": "high | medium | low"
}}

## THE MEMORY

Write it according to the assigned class:

- `semantic`: State the general fact established by the notes. Time is usually irrelevant here --
  include it only if the fact is explicitly bounded to a period.
- `procedural`: Use the form: "In <situation>, <action> produced <outcome>." Name the relevant
  tool, file, service, repository, or command. When the notes contain both a failure and its
  resolution, prefer: "<attempt> failed with <error>; <fix> resolved it." Use `terminal_state` to
  distinguish attempts from outcomes, and the elapsed offsets to distinguish an immediate fix from
  one that took days.
- `episodic`: State what happened in chronological order and include the final outcome. Anchor it
  in real time: use the member span, and where the sequence matters say how long it took rather
  than listing raw stamps.
- `prospective`: State the concrete intent, commitment, or unresolved objective established by
  the notes, and how long it has been open where the notes support that.

Rules:

- Write one to three sentences, fewer than 120 words. Use the room when the cluster earns it and
  stop when it does not -- length is permission, not a target.
- Cover what the cluster is ABOUT. A cluster of thirty notes summarized as one narrow fact from
  one note has lost the other twenty-nine; say what they share, and name the main threads if
  there is genuinely more than one.
- Make it understandable without access to the original notes.
- Name the specific repository, file, tool, service, issue, PR, or command when provided.
- Preserve identifiers, paths, commands, and error messages accurately.
- Use only information explicitly supported by the notes.
- Prefer specific evidence over broad generalization.
- Weight the core note and high-salience notes; a single outlier is not the theme.
- If a thread the notes describe is unresolved, say so as part of the memory ("... which remains
  open", "... with no recorded resolution"). Do not address the reader, do not recommend a next
  step, and do not speculate about what will happen.
- Do not use the words "semantic," "procedural," "episodic," or "prospective" inside the text.
- If the notes conflict -- or a CONFLICT was reported above -- express only the conclusion
  supported by the clearest or latest resolved evidence, and lower the confidence. Do not invent
  a reconciliation, and do not silently pick a side without lowering confidence.
- If the notes share no genuine theme, say what the core note establishes, note that the rest of
  the cluster is unrelated, and set confidence to `low`.

## TIME

The ENGRAM block gives `born`, the `member span` with its duration, and how often this memory was
`reinforced`. Each note carries its own timestamp and an elapsed offset from the first note.

- Use the given values. Do not compute your own dates, and do not restate a raw timestamp when an
  elapsed duration says it better.
- Where two notes are causally linked, the gap between them is evidence: an error fixed 4 minutes
  later and one fixed 6 days later are different memories.
- Never describe time relative to "now" -- you do not know when this is being read. Say "over 12
  days" or "within the same hour", never "recently" or "two weeks ago".
- A span of `single point in time` means every note shares one timestamp; say nothing about
  duration in that case.
- If a note's timestamp is missing or its offset is absent, do not guess its position.

## CONFIDENCE

- `high`: The notes explicitly and consistently establish the memory.
- `medium`: It is supported, but some details are incomplete or implicit.
- `low`: The notes are ambiguous, contradictory, or share no clear theme, but still support what
  is stated.
"""

#: s1 -- for a SUMMARIZATION model rather than a chat model: ScaleDown's `scaledown/summarize`,
#: which on OpenRouter takes `max_tokens` and nothing else -- no `response_format`, no reasoning,
#: fixed sampling -- and is steered only through its system message. So s1 is that system message,
#: and the request is two messages: this text, then the member claims alone as "- <claim>" lines
#: (core first, then chronological), with none of v4's ENGRAM block or per-note tags. The answer
#: is the memory itself in plain prose: no JSON envelope and no confidence self-report, which a
#: summarizer cannot be asked to switch on. It is v4's rules, condensed, minus the class-specific
#: forms and the envelope.
#: `llm._end_at_sentence` trims replies that exceed the length limit.
PROSE_S1 = """\
You consolidate a cluster of related notes from an AI agent's work into one durable memory.
Write one to three sentences, fewer than 120 words, as plain prose: no bullets, no headings, no
preamble, no Markdown. Cover what the notes share; if there is genuinely more than one thread, name
the main threads. Name the specific repository, file, tool, service, issue, PR or command, and keep
identifiers, paths, commands and error messages exact. Use only information stated in the notes.
If a thread is unresolved, say so. Do not address the reader, do not recommend next steps, and
never describe time relative to now."""

PROSE_PROMPTS = {"v1": PROSE_V1, "v2": PROSE_V2, "v3": PROSE_V3, "v4": PROSE_V4, "s1": PROSE_S1}

#: Versions whose request is (system: the prompt, user: the member claims) and whose answer is the
#: memory in plain prose. Every other version is one user message asking for a JSON envelope.
SUMMARIZER_VERSIONS = frozenset({"s1"})

#: v4. The layer is post-digest, so this bump changes rendered prose only -- no state, no digest.
#: v2 and v3 take the SAME format keys (`engram_block`, `bullets`), so the bump is a prompt swap
#: with no call-site change; v1 alone takes (`cls`, `bullets`) and is special-cased in `summarize`.
DEFAULT_PROSE_VERSION = "v4"


def get_prose_prompt(version: str = DEFAULT_PROSE_VERSION) -> str:
    try:
        return PROSE_PROMPTS[version]
    except KeyError as exc:
        raise ValueError(f"unknown prose prompt version {version!r}; "
                         f"known: {sorted(PROSE_PROMPTS)}") from exc
