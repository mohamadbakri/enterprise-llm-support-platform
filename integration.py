"""Inside the API container, verify pgvector and Redis without spending inference tokens."""

import os
import secrets

from relay.search import Index
from relay.store import Store


def verify():
    dsn = os.environ["DATABASE_URL"]
    index = Index(dsn)
    store = Store(dsn, os.environ["REDIS_URL"])
    assert (
        index.search("Will a worn battery be covered by the bike light warranty?")[0].id == "WAR-01"
    )
    assert store.order("rider", "R-1042")["days"] == 12
    assert store.order("other", "R-1042") is None
    session = secrets.token_hex(10)
    turn = {"question": "Warranty on a bike light?", "source": "WAR-01"}
    store.remember("rider", session, turn)
    assert store.history("rider", session) == [turn]
    assert not store.history("other", session)
    print("Passed pgvector search, PostgreSQL ownership and Redis isolation")


if __name__ == "__main__":
    verify()
