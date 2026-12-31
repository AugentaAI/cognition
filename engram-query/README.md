# Querying engrams

An engram groups related observations. `EngramInducedQueryProcessor`
takes a query embedder, a similarity kernel and two readers supplied by
the caller. Its `resolve_envelope` method returns the matching evidence
without calling an answer model.

## Offline example

Run this example with the [query package](pyproject.toml) and the
[embedding package](../ng-embedder/) installed. It searches two claims
without any consolidated engrams, using the same hashing embedder for
the claims and the question.

```python
from cognition.engram_query import (
    EngramInducedQueryProcessor, content_blocks, policy_kernel, resolve_embedder,
)

embedder = resolve_embedder({"kind": "hashing"})


class Notes:
    def read_all(self, scope):
        texts = ["The garden has rosemary.", "The shed holds a rake."]
        return [
            {"node_id": str(i), "text": text, "timestamp": "2025-04-01T12:00:00Z",
             "embedding": embedder.embed(text).tolist()}
            for i, text in enumerate(texts)
        ]


class NoEngrams:
    def living_engram_ids(self, scope):
        return []


processor = EngramInducedQueryProcessor(
    embedder=embedder, kernel=policy_kernel(), nodes=Notes(),
    engrams=NoEngrams(), retrieval="pool",
)
envelope = processor.resolve_envelope("example", "rosemary")
print(envelope.matched_node_id)  # 0
print(content_blocks(envelope, "content-v3"))
```

The example supplies only the methods needed for a pool without engrams.
See the [reader protocols](src/cognition/engram_query/stores.py) for the
complete interface and [sample readers](tests/sample_readers.py) for
in-memory examples. Each reader must select records for the requested
scope. The example uses a single fixed collection.

## Retrieval modes

| Mode | Evidence |
| --- | --- |
| `engram` (default) | Members of the best matching engram, plus its summary and history |
| `hybrid` | Dense and BM25 matches across living engrams, with the best matching engram as context |
| `pool` | Dense and BM25 matches across all retained claims, including those without an engram |
| `constraint` | Claims matching typed phrases, spans or keywords, with optional time windows |

For engram matching, `policy_kernel()` gives equal weight to similarity
with the individual observation and with its engram's normalized centroid.
`AlphaBlendedSimilarityKernel(alpha=...)` accepts a node weight strictly
between zero and one. Hybrid and pool modes combine the two ranked lists
by reciprocal rank fusion. Constraint search uses the recording time of a
claim to determine whether it falls inside a time window.

Pass `budget=context_budget(1500)` to `resolve_envelope` to bound the
estimated tokens used by the summary and evidence text. If the matched
claim alone exceeds the available budget, the processor raises
`EvidenceOverBudget`. Use `exclude_node_ids` to remove specific claims
from both matching and the returned evidence.

## Optional answer generation

`process(scope, query)` calls the supplied `Answerer` with the evidence
and returns the answer and envelope. The optional `resolve_answerer()`
uses an OpenAI-compatible endpoint and defaults to OpenRouter. External
requests send the question and selected evidence to that endpoint. They
require consent through `EIQP_ALLOW_EXTERNAL_MODEL=on` or the shared
`AUGENTA_ALLOW_EXTERNAL_MODEL=on` setting, and a key in
`EIQP_LLM_API_KEY` or `OPENROUTER_API_KEY`. The default embedding kind,
`bge-m3`, also uses a remote model. Select `hashing` explicitly for
offline embeddings as shown above.
