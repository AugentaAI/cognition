"""Stable engram identifiers across rebuilds.

The engine numbers engrams within a checkpoint. Rebuilding from scratch can
give the same group of nodes a different number. After a fold, compare its
memberships with the previous generation to assign stable IDs and report
births, updates, splits, merges and retirements.

Assignment is independent of input order, time and storage. IDs are derived
from the namespace and sequence number. Events contain IDs and counts only.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from operator import itemgetter
from types import MappingProxyType
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

#: The link test. Old identity A and new engram B are LINKED when
#: |A ∩ B| >= LINK_OVERLAP * min(|A|, |B|): the overlap coefficient. Not the engine's Jaccard
#: >= 0.3, because one pass may fold many epochs, and an engram that grew 5 -> 25 members
#: (Jaccard 0.2) or shrank 20 -> 5 (0.25) is still the same engram. A Fraction, so the threshold
#: is exact at every size rather than at the sizes a float happens to represent.
LINK_OVERLAP = Fraction(1, 2)

#: Use the first MINT_HEX digits of the hash. The final field is an integer,
#: so the namespace can contain the same separator without ambiguity.
MINT_VERSION = "eng/v1"
MINT_PREFIX = "eng_"
MINT_HEX = 24

BORN, UPDATE, SPLIT, MERGE, RETIRE = "born", "update", "split", "merge", "retire"
EVENT_KINDS = (BORN, UPDATE, SPLIT, MERGE, RETIRE)


def _label(value, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _count(value, what: str, minimum: int) -> int:
    # bool is an int to Python, and `True` as a seq is a bug upstream, not a 1.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{what} must be an integer >= {minimum}, got {value!r}")
    return value


def _node_set(members, what: str) -> FrozenSet[str]:
    # A bare string is iterable, and frozenset("n01") would quietly be {"n", "0", "1"}.
    if isinstance(members, (str, bytes)):
        raise ValueError(f"{what}: members must be a collection of node ids, not one string")
    out = frozenset(members)
    if not out:
        raise ValueError(f"{what}: an engram has at least one member")
    for node in out:
        _label(node, f"{what}: member node id")
    return out


def _keys(record, required: set, optional: set, what: str) -> None:
    if not isinstance(record, Mapping):
        raise ValueError(f"{what} must be an object, got {type(record).__name__}")
    missing, unknown = required - set(record), set(record) - required - optional
    if missing or unknown:
        raise ValueError(f"{what}: missing {sorted(missing)}, unknown {sorted(unknown)}")


@dataclass(frozen=True)
class Identity:
    """One published identity: the seq it was minted from, its members as the generation that
    published it saw them, and the engine id it had there (None where none was recorded).

    The state keeps `seq` because the id is a hash and cannot be read back, and the seq is the
    identity's age: when two links tie, the older identity wins."""

    seq: int
    members: FrozenSet[str]
    engine_id: Optional[str] = None

    def __post_init__(self):
        _count(self.seq, "identity seq", 1)
        object.__setattr__(self, "members", _node_set(self.members, f"identity seq {self.seq}"))
        if self.engine_id is not None:
            _label(self.engine_id, f"identity seq {self.seq}: engine_id")

    def to_dict(self) -> dict:
        out = {"seq": self.seq, "members": sorted(self.members)}
        if self.engine_id is not None:
            out["engine_id"] = self.engine_id
        return out

    @classmethod
    def from_dict(cls, record: Mapping) -> "Identity":
        _keys(record, {"seq", "members"}, {"engine_id"}, "identity")
        return cls(record["seq"], record["members"], record.get("engine_id"))


@dataclass(frozen=True)
class IdentityState:
    """The previous generation as identity sees it: every public id it published, and the next
    seq to mint from.

    Each namespace has its own sequence. Recorded engine IDs can only be
    reused when the new fold continues the previous checkpoint."""

    namespace: str
    next_seq: int = 1
    identities: Mapping[str, Identity] = field(default_factory=dict)

    def __post_init__(self):
        _label(self.namespace, "namespace")
        _count(self.next_seq, "next_seq", 1)
        identities: Dict[str, Identity] = {}
        for public_id, identity in self.identities.items():
            _label(public_id, "public id")
            if not isinstance(identity, Identity):
                raise ValueError(
                    f"{public_id}: expected an Identity, got {type(identity).__name__}")
            identities[public_id] = identity
        seqs = [identity.seq for identity in identities.values()]
        if len(set(seqs)) != len(seqs):
            raise ValueError("two identities share a seq; a seq mints exactly one id")
        if seqs and max(seqs) >= self.next_seq:
            raise ValueError(f"next_seq {self.next_seq} must exceed every minted seq ({max(seqs)})")
        engines = [i.engine_id for i in identities.values() if i.engine_id is not None]
        if len(set(engines)) != len(engines):
            raise ValueError("two identities claim one engine id; an anchor must be unambiguous")
        object.__setattr__(self, "identities", MappingProxyType(identities))

    def to_dict(self) -> dict:
        return {"namespace": self.namespace, "next_seq": self.next_seq,
                "identities": {pid: self.identities[pid].to_dict()
                               for pid in sorted(self.identities)}}

    @classmethod
    def from_dict(cls, record: Mapping) -> "IdentityState":
        _keys(record, {"namespace", "next_seq", "identities"}, set(), "identity state")
        identities = record["identities"]
        if not isinstance(identities, Mapping):
            raise ValueError("identity state: identities must be an object")
        return cls(record["namespace"], record["next_seq"],
                   {pid: Identity.from_dict(identity) for pid, identity in identities.items()})


@dataclass(frozen=True)
class Formed:
    """What one fold formed: engine id -> member node ids, for the living, client-facing engrams
    of its result. Engine ids are labels local to that fold."""

    engrams: Mapping[str, FrozenSet[str]] = field(default_factory=dict)

    def __post_init__(self):
        engrams = {_label(engine_id, "engine id"): _node_set(members, f"engram {engine_id}")
                   for engine_id, members in self.engrams.items()}
        object.__setattr__(self, "engrams", MappingProxyType(engrams))

    def to_dict(self) -> dict:
        return {engine_id: sorted(self.engrams[engine_id]) for engine_id in sorted(self.engrams)}

    @classmethod
    def from_dict(cls, record: Mapping) -> "Formed":
        if not isinstance(record, Mapping):
            raise ValueError("formed must be an object of engine id -> member node ids")
        return cls(dict(record))


@dataclass(frozen=True)
class IdentityEvent:
    """One thing that happened to one public id. The counts are `id`'s members before and after
    (0 before a birth, 0 after a retirement); `into` names a split's new ids, `absorbed` the ids
    a merge retired into this one. Ids and counts only, never text."""

    kind: str
    id: str
    members_before: int
    members_after: int
    into: Tuple[str, ...] = ()
    absorbed: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"event kind must be one of {EVENT_KINDS}, got {self.kind!r}")
        _label(self.id, "event id")
        _count(self.members_before, "members_before", 0)
        _count(self.members_after, "members_after", 0)
        object.__setattr__(self, "into", tuple(self.into))
        object.__setattr__(self, "absorbed", tuple(self.absorbed))
        if bool(self.into) != (self.kind == SPLIT) or bool(self.absorbed) != (self.kind == MERGE):
            raise ValueError("`into` belongs to a split and `absorbed` to a merge, and each "
                             "has one")

    def to_dict(self) -> dict:
        out = {"kind": self.kind, "id": self.id, "members_before": self.members_before,
               "members_after": self.members_after}
        if self.into:
            out["into"] = list(self.into)
        if self.absorbed:
            out["absorbed"] = list(self.absorbed)
        return out


@dataclass(frozen=True)
class Assignment:
    """`ids` maps every formed engine id to its public id. `minted` lists the ids this assignment
    created, in seq order; `retired` maps every id that stopped to its successor (the survivor
    that absorbed it) or None; `events` tells it in order; `next_state` is what the next fold is
    compared with."""

    ids: Mapping[str, str]
    minted: Tuple[str, ...]
    retired: Mapping[str, Optional[str]]
    events: Tuple[IdentityEvent, ...]
    next_state: IdentityState

    def to_dict(self) -> dict:
        return {"ids": dict(self.ids), "minted": list(self.minted), "retired": dict(self.retired),
                "events": [event.to_dict() for event in self.events],
                "next_state": self.next_state.to_dict()}


def mint_id(namespace: str, seq: int) -> str:
    """Derive a stable ID from a namespace and sequence number."""
    _label(namespace, "namespace")
    _count(seq, "seq", 1)
    digest = hashlib.sha256(f"{MINT_VERSION}|{namespace}|{seq}".encode("utf-8")).hexdigest()
    return MINT_PREFIX + digest[:MINT_HEX]


def _linked(shared: int, old_size: int, new_size: int) -> bool:
    return shared > 0 and shared >= LINK_OVERLAP * min(old_size, new_size)


def _rank(shared: int, old_size: int, new_size: int, old_seq: int,
          new_key: Tuple[Tuple[str, ...], str]) -> tuple:
    """Preference among linked pairs, best first: the larger Jaccard, then the larger overlap
    coefficient, then the OLDER identity, then the new engram's sorted members (then its engine
    id, which only two identical member sets ever reach). Every component is a property of the
    sets or of the state and none of arrival order, and the ratios are exact, so equal ratios tie
    exactly and the tie goes to the next component instead of to float rounding."""
    return (-Fraction(shared, old_size + new_size - shared),
            -Fraction(shared, min(old_size, new_size)), old_seq, new_key)


def assign_identities(state: IdentityState, formed: Formed, *, same_lineage: bool) -> Assignment:
    """Give every engram `formed` holds a public id, carrying `state`'s forward where an engram
    continues one.

    1. Anchor. When `same_lineage` (this fold continued the checkpoint `state` was published
       from), an identity whose recorded engine id is still formed keeps its id: the engine
       already matched it epoch by epoch, whatever its members drifted to.
    2. Link. Identity A and engram B are linked when |A ∩ B| >= LINK_OVERLAP * min(|A|, |B|).
    3. Continuity. Linked pairs, best first by `_rank`, are matched one to one; an engram matched
       to an identity carries its id, with an `update` when its members changed.
    4. Split. An unmatched engram linked to a matched identity is a child of its best-linked one,
       with a new id; the parent gets ONE `split` naming all of them.
    5. Merge. An unmatched identity linked to a matched engram is absorbed by its best-linked
       one: ONE `merge` on the survivor's id names all it absorbed, and each is retired with
       the survivor as its successor.
    6. Born / retire. Engrams linked to nothing are `born`; identities linked to nothing `retire`.

    Matching is maximal, so after (3) no linked pair has both ends free: every link left over
    is a split or a merge. New ids are minted from `state.next_seq` in event order: split
    children by parent age, then births, each group by member set."""
    if not isinstance(same_lineage, bool):
        raise ValueError(f"same_lineage must be a bool, got {same_lineage!r}")
    old, new = state.identities, formed.engrams
    new_key = {engine_id: (tuple(sorted(members)), engine_id) for engine_id, members in new.items()}

    owner: Dict[str, str] = {}  # public id -> the engine id that carries it on
    heir: Dict[str, str] = {}   # engine id -> the public id it carries

    if same_lineage:
        for public_id, identity in old.items():
            if identity.engine_id in new:
                owner[public_id], heir[identity.engine_id] = identity.engine_id, public_id

    # Overlaps through a node -> identity index: O(sum of members), not O(|old| * |new|).
    holders: Dict[str, List[str]] = defaultdict(list)
    for public_id, identity in old.items():
        for node in identity.members:
            holders[node].append(public_id)
    links: List[tuple] = []
    for engine_id, members in new.items():
        shared = Counter(public_id for node in members for public_id in holders.get(node, ()))
        for public_id, count in shared.items():
            identity = old[public_id]
            if _linked(count, len(identity.members), len(members)):
                links.append((_rank(count, len(identity.members), len(members), identity.seq,
                                    new_key[engine_id]), public_id, engine_id))
    # The rank alone orders them: it is unique per pair (a seq names one identity, a member key
    # one engram), so nothing the input's order decided survives the sort.
    links.sort(key=itemgetter(0))

    for _, public_id, engine_id in links:
        if public_id not in owner and engine_id not in heir:
            owner[public_id], heir[engine_id] = engine_id, public_id

    # Best first, so the first link an unmatched side meets is its best one.
    children: Dict[str, List[str]] = defaultdict(list)     # parent public id -> engine ids
    absorbed_by: Dict[str, List[str]] = defaultdict(list)  # surviving engine id -> public ids
    split_off, absorbed = set(), set()
    for _, public_id, engine_id in links:
        if engine_id not in heir and engine_id not in split_off:
            split_off.add(engine_id)
            children[public_id].append(engine_id)
        if public_id not in owner and public_id not in absorbed:
            absorbed.add(public_id)
            absorbed_by[engine_id].append(public_id)

    ids: Dict[str, str] = dict(heir)
    seq_of: Dict[str, int] = {public_id: old[public_id].seq for public_id in owner}
    minted: List[str] = []
    events: List[IdentityEvent] = []
    retired: Dict[str, Optional[str]] = {}
    next_seq = state.next_seq

    def mint(engine_id: str) -> str:
        nonlocal next_seq
        public_id = mint_id(state.namespace, next_seq)
        if public_id in old or public_id in seq_of:
            raise ValueError(f"minted {public_id} from seq {next_seq}, which the state already "
                             f"holds: its ids were not minted in namespace {state.namespace!r}")
        ids[engine_id], seq_of[public_id] = public_id, next_seq
        minted.append(public_id)
        next_seq += 1
        return public_id

    def by_members(engine_ids: Iterable[str]) -> List[str]:
        return sorted(engine_ids, key=new_key.__getitem__)

    for public_id in sorted(owner, key=lambda pid: old[pid].seq):
        engine_id = owner[public_id]
        before, after = len(old[public_id].members), len(new[engine_id])
        if old[public_id].members != new[engine_id]:
            events.append(IdentityEvent(UPDATE, public_id, before, after))
        if children[public_id]:
            into = tuple(mint(child) for child in by_members(children[public_id]))
            events.append(IdentityEvent(SPLIT, public_id, before, after, into=into))
        if absorbed_by[engine_id]:
            gone = tuple(sorted(absorbed_by[engine_id], key=lambda pid: old[pid].seq))
            events.append(IdentityEvent(MERGE, public_id, before, after, absorbed=gone))
            retired.update(dict.fromkeys(gone, public_id))
    for engine_id in by_members(engine_id for engine_id in new if engine_id not in ids):
        events.append(IdentityEvent(BORN, mint(engine_id), 0, len(new[engine_id])))
    for public_id in sorted((pid for pid in old if pid not in owner and pid not in absorbed),
                            key=lambda pid: old[pid].seq):
        events.append(IdentityEvent(RETIRE, public_id, len(old[public_id].members), 0))
        retired[public_id] = None

    next_state = IdentityState(state.namespace, next_seq, {
        ids[engine_id]: Identity(seq_of[ids[engine_id]], members, engine_id)
        for engine_id, members in new.items()})
    return Assignment(ids=MappingProxyType(dict(sorted(ids.items()))), minted=tuple(minted),
                      retired=MappingProxyType(dict(sorted(retired.items()))),
                      events=tuple(events), next_state=next_state)
