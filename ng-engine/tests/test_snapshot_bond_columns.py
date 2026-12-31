"""Schema-6 snapshots store the bond table as columns.

The values and the order must come back exactly: the bond table's order is the order the fold
reads it in, so a restored graph that iterated differently would fold differently."""
import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine.persistence import _bonds_from_columns, _bonds_to_columns
from cognition.ng_engine.plasticity import Bond
from cognition.ng_engine.synthetic import T0


def _bonds(seed=0, n_ids=40, n_bonds=300, snn=True):
    rng = np.random.default_rng(seed)
    ids = [f"n{i:03d}" for i in range(n_ids)]
    cold = [f"cold{i}" for i in range(5)]                 # endpoints outside the active set
    everyone = ids + cold
    out = []
    for _ in range(n_bonds):
        a, b = sorted(rng.choice(everyone, 2, replace=False))
        born = T0 + timedelta(hours=int(rng.integers(0, 30)))   # shared instants, as arrivals share
        out.append(Bond(a_id=a, b_id=b, semantic=float(rng.uniform(0.1, 1.0)),
                        phi=float(rng.uniform(0.01, 3.0)),
                        born_t=born if rng.uniform() > 0.1 else None,
                        last_reinforced_t=born + timedelta(days=1) if rng.uniform() > 0.5 else None,
                        reinforcements=int(rng.integers(0, 9)),
                        telemetry=float(rng.choice([1.0, 0.5, 0.25])),
                        snn=float(rng.uniform(0.05, 1.0)) if snn and rng.uniform() > 0.5 else 1.0))
    return ids, out


@pytest.mark.parametrize("snn", [True, False])
def test_columns_round_trip_every_field_in_order(snn):
    ids, bonds = _bonds(snn=snn)
    cols = json.loads(json.dumps(_bonds_to_columns(bonds, ids)))      # through real JSON
    back = _bonds_from_columns(cols, ids)
    fields = ("a_id", "b_id", "semantic", "phi", "born_t", "last_reinforced_t",
              "reinforcements", "telemetry", "snn")
    assert [tuple(getattr(b, f) for f in fields) for b in back] == \
           [tuple(getattr(b, f) for f in fields) for b in bonds]
    assert ("snn" in cols) == snn
    assert cols["extra_ids"] and all(x.startswith("cold") for x in cols["extra_ids"])


def test_columns_are_much_smaller_than_one_object_per_bond():
    ids, bonds = _bonds(n_bonds=2000)
    per_bond = [{"a_id": b.a_id, "b_id": b.b_id, "semantic": b.semantic, "phi": b.phi,
                 "born_t": b.born_t.isoformat() if b.born_t else None,
                 "last_reinforced_t": (b.last_reinforced_t.isoformat()
                                       if b.last_reinforced_t else None),
                 "reinforcements": b.reinforcements, "telemetry": b.telemetry} for b in bonds]
    assert len(json.dumps(_bonds_to_columns(bonds, ids))) < 0.7 * len(json.dumps(per_bond))


@pytest.mark.parametrize("break_it", ["ragged", "endpoint"])
def test_a_corrupt_table_is_refused(break_it):
    ids, bonds = _bonds(n_bonds=20)
    cols = _bonds_to_columns(bonds, ids)
    if break_it == "ragged":
        cols["phi"] = cols["phi"][:-1]
    else:
        cols["b"][3] = len(ids) + len(cols["extra_ids"])
    with pytest.raises(ValueError):
        _bonds_from_columns(cols, ids)
