"""The `partition` extra: METIS is installed at the exact pinned version and partitions.

Nothing in the engine imports pymetis yet; this pins the dependency before the capped second
consolidation stage starts using it. The version check matters because a stage-2 partition is
recomputed on every snapshot restore, so a silent upgrade could re-form different membranes from
the same state."""
from importlib.metadata import version

import pymetis

PINNED = "2025.2.2"


def test_pymetis_is_the_pinned_version():
    assert version("pymetis") == PINNED


def test_pymetis_splits_a_dumbbell_at_its_bridge():
    # two triangles {0,1,2} and {3,4,5} joined by the single edge 2-3
    adjacency = [[1, 2], [0, 2], [0, 1, 3], [2, 4, 5], [3, 5], [3, 4]]
    _, membership = pymetis.part_graph(2, adjacency=adjacency)
    left, right = set(membership[:3]), set(membership[3:])
    assert len(left) == 1 and len(right) == 1 and left != right
