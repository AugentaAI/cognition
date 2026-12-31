# Cognition

Cognition is a read-only archive of Augenta's research on how to group and
retrieve observations from a stream of text. The Python packages extract
claims from messages and documents, represent those claims as vectors, and
group related claims into topics called *engrams*. A query can then retrieve
the observations behind a topic.

The [preprint](paper/adaptive-consolidation.pdf) describes the algorithm,
its limitations and the original experiments. The [LaTeX source](paper/adaptive-consolidation.tex)
and [numerical example](paper/check_example.py) accompany it. The example
uses synthetic data. The historical experiment datasets are not included.

This legacy software is provided for study. It is no longer maintained.
Storage and application integrations are outside the archive. The standalone
engine accepts jobs in memory or as JSON, and the query library takes readers
supplied by the caller.

## Try the numerical example

Use Python 3.14 or later in a virtual environment. From the repository root,
install the three local distributions together and run the example.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./at-classifier ./llm-transport ./ng-engine
python paper/check_example.py
```

The script checks the spectrum of an eight-node graph, recovers two groups
of four nodes, and compares the simulated heat flow with the analytic solution.
It requires no model, credentials or external data.

## Packages

Each directory builds a separate distribution under the shared Python
namespace `cognition`. Install the local paths together so sibling imports
resolve to the versions in this archive.

| Package | Role |
| --- | --- |
| [at_classifier](at-classifier/) | Estimate a memory class from an agent trajectory. |
| [ng_wpc_p](ng-wpc-p/) | Extract single-topic claims and validate their sources. |
| [phrases](phrases/) | Extract and normalize identifiers, locations, quantities and times. |
| [ng_embedder](ng-embedder/) | Encode claim text and prepare batches of vectors. |
| [ng_engine](ng-engine/) | Form topics, compute salience and evolve a checkpoint. |
| [ng_fold](ng-fold/) | Match topic identities across successive partitions. |
| [engram_query](engram-query/) | Retrieve evidence and assemble context for a question. |
| [llm_transport](llm-transport/) | Handle optional remote model requests and consent checks. |

## Run the offline tests

The tests use synthetic records, local servers and stubbed responses. The
TLS tests require the `openssl` command. In the same virtual environment, run

```sh
python -m pip install './at-classifier[test]' './llm-transport[test]' './phrases[test]' \
  './ng-engine[test]' './ng-wpc-p[test]' './ng-embedder[test]' \
  './ng-fold[test]' './engram-query[test]'
python -m pytest -q */tests tests-e2e --ignore=tests-e2e/test_live_openrouter.py \
  --ignore=ng-engine/tests/test_ng_llm_live.py
```

The [integration tests](tests-e2e/) exercise extraction through topic formation.
Live tests send text to remote models and may incur charges. They are optional.

## Licenses

All code, including the [numerical example](paper/check_example.py), is
licensed under the [Apache License, Version 2.0](LICENSE).

The preprint *Adaptive Topic Consolidation for Text Streams* by Kevin Bedoya
and Richard Ortega is licensed under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
This license applies only to the [PDF](paper/adaptive-consolidation.pdf)
and [LaTeX manuscript](paper/adaptive-consolidation.tex). See the
[full license text](paper/LICENSE).
