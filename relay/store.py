"""Customer-scoped orders and compare-and-set review decisions."""

import json
from threading import Lock

import psycopg
from psycopg.rows import dict_row
from redis import Redis

SEED = [
    ("R-1042", "rider", "Trail light", "delivered", 12),
    ("R-1088", "rider", "Saddle bag", "delivered", 43),
    ("R-2031", "other", "Rain cover", "in transit", None),
]


class Store:
    def __init__(self, dsn="", redis_url="", cache=None):
        self.dsn = dsn
        self.redis = (
            cache
            if cache is not None
            else (
                Redis.from_url(
                    redis_url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3
                )
                if redis_url
                else None
            )
        )
        self.lock = Lock()
        self.cases = {}
        if self.redis is not None:
            self.redis.ping()
        if dsn:
            with psycopg.connect(dsn) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS relay_orders(
                order_id text PRIMARY KEY, owner_id text NOT NULL, product text NOT NULL,
                status text NOT NULL, days integer)""")
                db.execute("""CREATE TABLE IF NOT EXISTS relay_cases(
                order_id text PRIMARY KEY REFERENCES relay_orders, state text NOT NULL DEFAULT 'pending'
                CHECK(state IN ('pending','approved','declined')), created_at timestamptz DEFAULT now(),
                decided_at timestamptz)""")
                for row in SEED:
                    db.execute(
                        "INSERT INTO relay_orders VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                        row,
                    )

    def order(self, owner, oid):
        if self.dsn:
            with psycopg.connect(self.dsn, row_factory=dict_row) as db:
                return db.execute(
                    "SELECT product,status,days FROM relay_orders WHERE owner_id=%s AND order_id=%s",
                    (owner, oid),
                ).fetchone()
        return next(
            (
                dict(product=p, status=s, days=d)
                for k, o, p, s, d in SEED
                if o == owner and k == oid
            ),
            None,
        )

    def submit(self, owner, oid):
        row = self.order(owner, oid)
        if not row or row["status"] != "delivered" or not 0 <= row["days"] <= 30:
            return None
        if self.dsn:
            with psycopg.connect(self.dsn) as db:
                db.execute(
                    "INSERT INTO relay_cases(order_id) VALUES(%s) ON CONFLICT DO NOTHING", (oid,)
                )
                return db.execute(
                    "SELECT state FROM relay_cases WHERE order_id=%s", (oid,)
                ).fetchone()[0]
        with self.lock:
            return self.cases.setdefault(oid, "pending")

    def pending(self):
        if self.dsn:
            with psycopg.connect(self.dsn) as db:
                return [
                    r[0]
                    for r in db.execute(
                        "SELECT order_id FROM relay_cases WHERE state='pending' ORDER BY created_at"
                    )
                ]
        with self.lock:
            return [k for k, v in self.cases.items() if v == "pending"]

    def decide(self, oid, state):
        if self.dsn:
            with psycopg.connect(self.dsn) as db:
                return (
                    db.execute(
                        """UPDATE relay_cases SET state=%s,decided_at=now()
                    WHERE order_id=%s AND state='pending'""",
                        (state, oid),
                    ).rowcount
                    == 1
                )
        with self.lock:
            if self.cases.get(oid) != "pending":
                return False
            self.cases[oid] = state
            return True

    def history(self, owner, session):
        if self.redis is None:
            return []
        return [json.loads(s) for s in self.redis.lrange(f"relay:v1:{owner}:{session}", 0, 2)]

    def remember(self, owner, session, turn):
        if self.redis is not None:
            k = f"relay:v1:{owner}:{session}"
            with self.redis.pipeline() as pipe:
                pipe.lpush(k, json.dumps(turn)).ltrim(k, 0, 2).expire(k, 900).execute()
