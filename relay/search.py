import hashlib
import json
from functools import lru_cache

import psycopg

from .contracts import ROOT, Passage

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DOCS = json.loads((ROOT / "policies.json").read_text(encoding="utf-8"))
CORPUS = hashlib.sha256((REV + json.dumps(DOCS)).encode()).hexdigest()[:16]


class Index:
    """One reviewed section per chunk. Exact cosine retrieval for this tiny catalog."""

    def __init__(self, dsn=""):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL, revision=REV, device="cpu")
        self.dsn = dsn
        self.matrix = self.model.encode(
            [p["title"] + ". " + p["text"] for p in DOCS],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if dsn:
            with psycopg.connect(dsn) as db:
                db.execute("CREATE EXTENSION IF NOT EXISTS vector")
                db.execute("""CREATE TABLE IF NOT EXISTS relay_chunks(
                    corpus text, id text, embedding vector(384) NOT NULL, PRIMARY KEY(corpus,id))""")
                for p, vec in zip(DOCS, self.matrix, strict=True):
                    db.execute(
                        """INSERT INTO relay_chunks VALUES (%s,%s,%s::vector)
                        ON CONFLICT (corpus,id) DO UPDATE SET embedding=EXCLUDED.embedding""",
                        (CORPUS, p["id"], json.dumps(vec.tolist())),
                    )

    @lru_cache(maxsize=128)
    def _embed(self, query):
        return self.model.encode(query, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query, k=3):
        vec = self._embed(query)
        if self.dsn:
            with psycopg.connect(self.dsn) as db:
                rows = db.execute(
                    """SELECT id, 1-(embedding <=> %s::vector) AS score
                    FROM relay_chunks WHERE corpus=%s ORDER BY score DESC,id LIMIT %s""",
                    (json.dumps(vec.tolist()), CORPUS, k),
                ).fetchall()
        else:
            rows = sorted(
                [(p["id"], float(s)) for p, s in zip(DOCS, self.matrix @ vec, strict=True)],
                key=lambda x: (-x[1], x[0]),
            )[:k]
        lookup = {p["id"]: p for p in DOCS}
        return [Passage(**lookup[key], score=round(score, 5)) for key, score in rows]
