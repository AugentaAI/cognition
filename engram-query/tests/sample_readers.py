"""Small in-memory fixtures for query tests."""
from collections import defaultdict
from hashlib import sha256

from cognition.phrases import annotate_rule


class Nodes:
    """Plain records without stored phrases."""

    def __init__(self, records=()):
        self.records = {n["node_id"]: n for n in records}

    def read_all(self, scope):
        return list(self.records.values())


class AnnotatedNodes:
    def __init__(self):
        self.records = defaultdict(dict)
        self.annotations = {}

    def upsert_nodes(self, scope, records):
        for r in records:
            self.records[scope][r["node_id"]] = r

    def retract_nodes(self, scope, ids):
        for node_id in ids:
            del self.records[scope][node_id]

    def read_all(self, scope):
        return list(self.records[scope].values())

    def read_index(self, scope):
        return self.read_all(scope)

    def read_by_ids(self, scope, ids):
        return [self.records[scope][n] for n in ids if n in self.records[scope]]

    def annotate(self, scope, ids):
        for record in self.read_by_ids(scope, ids):
            text, at = record["text"], record["timestamp"]
            self.annotations[scope, record["node_id"]] = (text, [
                {"source": "rule", "type": p.type, "value_norm": p.value_norm,
                 "num_value": p.num_value, "t_from": p.t_from, "t_to": p.t_to}
                for p in annotate_rule(text, at)])

    def add_span(self, scope, node_id, raw):
        self.annotations[scope, node_id][1].append({"source": "model", "value_raw": raw})

    def read_phrases(self, scope, ids):
        result = []
        for record in self.read_by_ids(scope, ids):
            node_id = record["node_id"]
            text, rows = self.annotations.get((scope, node_id), (None, []))
            if text == record["text"]:
                result.extend({"node_id": node_id, **r} for r in rows)
        return result

    def read_coverage(self, scope, ids):
        return [{"node_id": n, "source": "rule", "unknown_types": [],
                 "text_sha": sha256(self.annotations[scope, n][0].encode()).hexdigest()}
                for n in ids if (scope, n) in self.annotations]


class Engrams:
    def __init__(self):
        self.records = defaultdict(dict)
        self.history = {}

    def add(self, scope, eid, members, *, status="active", **fields):
        self.records[scope][eid] = {"engram_id": eid, "member_ids": list(members),
                                    "status": status, **fields}

    def get_engram(self, scope, engram_id):
        return self.records[scope].get(engram_id)

    def member_node_ids(self, scope, engram_id):
        return self.records[scope][engram_id]["member_ids"]

    def is_living(self, engram):
        return engram["status"] == "active"

    def living_engram_ids(self, scope):
        return [eid for eid, r in self.records[scope].items() if self.is_living(r)]

    def count_living(self, scope):
        return len(self.living_engram_ids(scope))

    def ledger_data(self, scope, engram_id):
        return self.history.get((scope, engram_id), ([], []))


def sample_corpus(records, make_node, forgotten=()):
    scope = "example"
    nodes, engrams = AnnotatedNodes(), Engrams()
    nodes.upsert_nodes(scope, [make_node(n) for n in records])
    for eid in sorted({row[0] for row in records.values() if row[0]}):
        engrams.add(scope, eid, [n for n, row in records.items() if row[0] == eid],
                    summary=f"about {eid}", born_t="2026-10-04T13:00:00Z",
                    memory_class="episodic", status="forgotten" if eid in forgotten else "active")
    return scope, nodes, engrams
