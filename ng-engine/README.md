# `cognition.ng_engine`

This legacy Python library consolidates embedded observations into memories called
*engrams*. A graph connects related observations. The graph Laplacian governs how
regions called *membranes* form, how activation spreads through them as heat, and how
decaying bonds lead to forgetting.

## Run a fold

From the repository root, use Python 3.14 or later in a virtual environment.

```bash
python -m pip install -e ./at-classifier -e ./llm-transport -e './ng-engine[test]'
python -m pytest ng-engine/tests
```

A fold replays timestamped observations and activations up to a reference time.
This example uses a supplied vector, so it runs offline.

```python
from cognition.ng_engine.application import run_job

result = run_job({
    "exp_nodes": [{
        "node_id": "n1",
        "timestamp": "2026-01-01T10:00:00Z",
        "text": "The library opens at nine on weekdays.",
        "embedding": [1.0, 0.0],
    }],
    "activations": [],
    "t_now": "2026-01-01T11:00:00Z",
    "prose_mode": "disabled",
})
print(result["summary"]["active_nodes"])  # 1
```

The CLI accepts the same JSON job with inline prose. To save the exact checkpoint
bytes alongside the result, run

```bash
python -m cognition.ng_engine.cli --job job.json --out result.json --snapshot-out snapshot.json
```

To continue, pass the saved text as `prev_snapshot`, the result's digest as `prev_digest`
and earlier node records, including their vectors, as `prev_nodes`. The snapshot omits
embeddings. See [the application entry point](src/cognition/ng_engine/application.py)
for the in-process `embedding_source` option and the full result format.

## Membrane formation

`NGConfig()` uses `membrane_fold="recursive"`. Each region splits again while its
own spectrum supports a split. The leaves form a flat `MembraneSet`. The defaults stop
splitting below eight nodes, reattach parts smaller than four and limit depth to four.
Use `membrane_fold="flat"` for a single partition or an explicit `m_membranes` count.

Snapshots without a fold-mode key restore as flat. Continuations inherit the snapshot
mode and reject an explicitly different mode. Rebuild from the source nodes to change it.

The optional `membrane_token_cap` adds a second partitioning stage. Install the
`partition` extra for this mode. The engine sums each member's `token_count` or
estimates it with `ceil(len(text) / 3.5)`. METIS partitions oversized membranes
using effective bonds and co-session bonds weighted by `cosession_beta`. Single moves
then refine the split. The engine measures permeability using effective bonds alone.

`MembraneSet.cap_splits` lists the splits and `summary()["membranes_capped"]` counts
them. An individual claim larger than the cap occupies its own part. Partitions can vary
between builds of PyMetis. Restoring a checkpoint requires the same cap and beta.

With `preserve_distinct_observations=True`, two similar observations can merge only
when their text, timestamp and semantic frame also match. The default is `False`.

## Incremental nearest neighbours

With incremental kNN enabled, each novelty batch supplies its accepted rows' float32
new-to-old products and the upper triangle of its new-to-new block. Both endpoints
receive the same value. Droplets are excluded. A later batch's new-to-old block covers
cross-batch pairs. Batches end before activations and consolidations. Their candidates
accumulate in a bounded shadow of the buckets, so spark-time shared-neighbour reads
still see the previous consolidation. The shadow uses O(active nodes × bucket width)
space, plus the existing batch products. It does not retain a full Gram matrix.

Unbatched rebirth rows supply their missing pairs at refresh, with the later endpoint
owning the value. Compaction lowers exact depths as before. Repair keeps retained pair
values, computes missing candidates once, and feeds both endpoints without duplicates.
If at least half the rows need repair, or legacy buckets contain two different values
for a retained pair, a full symmetric refresh replaces the pair sources together.
Disabling incremental kNN also keeps the full symmetric path.

The two matrix multiplication paths can round differently in float32, changing the
order of nearly tied neighbours. See [persistence.py](src/cognition/ng_engine/persistence.py)
for the conditions under which resuming a snapshot reproduces a full replay.

## Heat and retention

`NGConfig.heat_bin_days` defaults to zero, which evolves heat at each event.
A positive value groups deposits into time bins. Each deposit diffuses and decays
for its own elapsed time, using the bonds present at the close of the bin. Reading
heat, consolidating or taking a snapshot closes the bin.

Diffusion conserves heat up to numerical precision. Recency decay reduces it.
For a membrane on the smaller side of a cut, starting from its degree profile,
the initial rate of heat loss equals its permeability. Long-run retention depends
on the rest of the graph. The Cheeger inequality bounds the second eigenvalue
using the minimum conductance over all cuts and gives no such guarantee for a
particular membrane.

Use `replay(..., retention_probe=True)` to record retention in the chronicle.
See [heat.py](src/cognition/ng_engine/heat.py) and
[the heat tests](tests/test_ng_heat.py) for the derivation and numerical checks.

## Optional model summaries

The default extractive summaries run offline. With model summaries enabled, the
engine sends member text and potentially identifying details to a configured
OpenAI-compatible endpoint. Requests can incur charges. They run after computing
the snapshot digest and leave the stored graph unchanged. Failed requests fall
back to extractive text.

The prose layer requires `NEUROGENESIS_LLM_PROSE=on`, consent through
`NEUROGENESIS_ALLOW_EXTERNAL_MODEL=on` or the shared transport setting, and
`NEUROGENESIS_LLM_API_KEY` or `OPENROUTER_API_KEY`. The default endpoint is
OpenRouter. `NEUROGENESIS_LLM_ENDPOINT` overrides the HTTPS base URL and
`NEUROGENESIS_LLM_MODEL` selects the model. See [llm.py](src/cognition/ng_engine/llm.py)
for request limits, timeouts, optional validation and model defaults.
