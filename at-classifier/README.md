# `cognition.at_classifier` — the AT (agent-trajectory) classifier

A deterministic, standard-library classifier used by `cognition.ng_engine` and
`cognition.ng_wpc_p`. Each call classifies one node, a claim with a structural
frame and source citations. A single conversation turn can yield several nodes.

## API

```python
from cognition.at_classifier import (
    CLASSES, TRAJECTORY_TO_TCLASS,
    class_posterior, trajectory_class, argmax, entropy, to_posterior,
)

CLASSES  # ("semantic", "procedural", "episodic", "prospective") — the single source of truth

# THE producer: a normalized posterior over the four t-classes from (text, frame).
post = class_posterior("run the migration then push the image", {"modality": "agent-trajectory",
                                                          "role": "tool", "tools": ["bash"]})
# -> {"semantic": ..., "procedural": ..., "episodic": ..., "prospective": ...}  (sums to 1.0)

argmax(post)          # canonical hard class (procedural-first tie-break)
entropy(post)         # Shannon bits, 0 (certain) .. 2 (uniform over 4)
to_posterior("procedural")   # one-hot posterior from a legacy hard class
trajectory_class("Read the file", {"role": "tool"})  # fine-grained label -> t-class via TRAJECTORY_TO_TCLASS (provenance only)
```

### Input `frame` contract

`class_posterior` reads exactly three frame fields (plus `text`):

| field | values | effect |
|---|---|---|
| `modality` | `"agent-trajectory"` → structural path; else raw-text path | top-level branch |
| `role` | `tool` \| `session` \| `user` \| `assistant` | structural mass (agent-trajectory only) |
| `tools` | list; presence ⇒ procedural | structural mass (agent-trajectory only) |

### Output

The four probabilities sum to one. A uniform prior (`_PRIOR = 0.08`) leaves
room for label propagation. Results depend only on `text` and `frame`.

The trajectory classifier uses the role and tools in the frame. With text
alone it relies on wording. The offline `IdentitySynthesizer` chooses its
label with `argmax(class_posterior(...))`.

## Install & test

```bash
python -m pip install -e 'at-classifier[test]'
python -m pytest at-classifier/tests -q
```

**IDE note:** editable installs of PEP 420 namespace packages use an import hook that some IDEs don't
resolve for autocomplete. If needed, reinstall with setuptools' compat mode:
`python -m pip install -e at-classifier --config-settings editable_mode=compat`.
