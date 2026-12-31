"""Keep a search and its evidence reads on one consistent snapshot.

Use the projection reader's snapshot context if provided. For readers sharing
a SQL client, use a repeatable read transaction. A transaction on one client
cannot cover other connections, so mismatched clients get no transaction.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import ContextManager, Iterator, Optional

#: The isolation the snapshot asks for. REPEATABLE READ is enough — every statement in the
#: block reads the snapshot the first statement took — and it cannot fail with a serialization
#: error the way SERIALIZABLE can on a read-only block racing a writer.
SNAPSHOT_SQL = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"


def read_snapshot(engrams, search=None, nodes=None) -> ContextManager[None]:
    """A context manager under which S2–S4 read one committed state, or a no-op.

    `engrams` supplies a shared SQL client or a local publication snapshot; `search` and
    `nodes` are the other parties, checked for SQL client disagreement."""
    db = getattr(engrams, "sql", None)
    if db is None or not hasattr(db, "transaction") or not hasattr(db, "exec"):
        snapshot = getattr(engrams, "snapshot", None)
        return snapshot() if snapshot is not None else nullcontext()
    for other in (_client_of(search, "db"), _client_of(_innermost(nodes), "sql")):
        if other is not None and other is not db:
            return nullcontext()
    return _snapshot(db)


@contextmanager
def _snapshot(db) -> Iterator[None]:
    # Set isolation when the transaction opens. Inside an outer transaction,
    # `read_only_snapshot` refuses and the fallback would create a savepoint
    # where PostgreSQL rejects SET TRANSACTION.
    one_statement = getattr(db, "read_only_snapshot", None)
    if one_statement is not None:
        with one_statement():
            yield
        return
    with db.transaction():
        db.exec(SNAPSHOT_SQL)
        yield


def _client_of(party, attr: str) -> Optional[object]:
    return None if party is None else getattr(party, attr, None)


def _innermost(reader):
    while (inner := getattr(reader, "inner", None)) is not None:
        reader = inner
    return reader
