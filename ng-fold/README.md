# Stable engram IDs

When a fresh fold groups observations, it may assign a different local ID
to an existing group. `assign_identities` uses membership overlap to track
an engram across folds. It also reports births, updates, splits, merges
and retirements.

```python
from cognition.ng_fold import Formed, IdentityState, assign_identities

first = assign_identities(
    IdentityState("garden"), Formed({"e001": ["rosemary", "sage"]}),
    same_lineage=False,
)
rebuilt = assign_identities(
    first.next_state, Formed({"e009": ["rosemary", "sage", "mint"]}),
    same_lineage=False,
)
assert first.ids["e001"] == rebuilt.ids["e009"]
```

Keep `next_state` for the next comparison. Use `same_lineage=True`
only when the fold continues the previous checkpoint and its local
IDs still identify the same groups. The [fixtures](tests/fixtures/engram-identity/)
illustrate how the matching rules resolve ties and changes in membership.
