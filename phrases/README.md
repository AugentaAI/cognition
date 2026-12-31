# `cognition.phrases`

Extract typed phrases from a claim and normalize their values for lookup.

| Pass | Types | Method |
|---|---|---|
| Rule | identifier, time, quantity, location | `annotate_rule(text, anchor)` uses patterns, anchored dates and unit conversion. |
| Model | action, state, intent, constraint, causal, certainty | `model_request` builds a request from candidate spans. The caller supplies the response to `rows_from_decision`. |

The package uses the Python standard library. The tests use `llm-transport`
to validate the question map and pin a digest of annotations for a synthetic
corpus. The question set is versioned as `model-v1` and the rules as `rule-v2`.
