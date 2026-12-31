# Embedding claims

The encoders return a unit vector for text with usable features and `None`
when they cannot form a vector. The default hashing encoder needs no model
weights or network access.

```python
from cognition.ng_embedder.embedding import HashingEmbedder

encoder = HashingEmbedder(dim=64)
vector = encoder.embed("The shed holds a rake.")
assert vector.shape == (64,)
```

Use `TfidfEmbedder` for a vocabulary fitted to a fixed corpus, or install the
`st` extra for `SentenceTransformerEmbedder`. The optional remote BGE-M3
adapter needs the `tokenizer` extra, credentials and explicit consent to send text.

[embed_batch](src/cognition/ng_embedder/core.py) returns the scope, records
and skipped node IDs. To persist a batch, pass `process_batch` a store with
an `upsert_nodes(scope, records, fingerprint)` method. Treat vectors with
different encoder fingerprints as distinct spaces.
