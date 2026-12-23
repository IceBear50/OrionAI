"""One-time setup for the hosted demo: load the document index and prepare Postgres."""

import json
from pathlib import Path

import numpy as np
import psycopg2

from app.config import settings
from app.models import RetrievedChunk
from app.services.embedding_service import embed_texts
from app.services.reranking import Reranker
from app.services.vector_store import ensure_collection, get_client, sparse_search, upsert_chunks

ROOT = Path(__file__).resolve().parent.parent
INDEX = Path(__file__).resolve().parent / "index"
MIGRATIONS = ROOT / "seed" / "migrations"


def load_index() -> None:
    ensure_collection()
    if get_client().count(settings.qdrant_collection).count:
        return
    with open(INDEX / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [RetrievedChunk(**json.loads(line)) for line in f]
    vectors = np.load(INDEX / "vectors.npy").tolist()
    for start in range(0, len(chunks), 256):
        upsert_chunks(chunks[start : start + 256], vectors[start : start + 256])


def warm_up() -> None:
    """Load both models and build the keyword index before the first visitor asks."""
    embed_texts(["warm up"])
    sparse_search("warm up")
    Reranker().rerank("warm up", [RetrievedChunk(text="warm up", source="warm up")])


def prepare_database() -> None:
    """Seed the synthetic ops data on first run, then keep its dates recent.

    The data ends on a fixed day, so without the shift a question like
    "incidents in the last 30 days" would return nothing a few months later.
    """
    conn = psycopg2.connect(settings.database_url)
    try:
        with conn, conn.cursor() as cur:  # one transaction: a failed seed rolls back
            cur.execute("SELECT pg_advisory_xact_lock(727274)")
            cur.execute("SELECT to_regclass('public.oncall_logs')")
            if cur.fetchone()[0] is None:
                for path in sorted(MIGRATIONS.glob("*.sql")):
                    cur.execute(path.read_text(encoding="utf-8"))

            cur.execute("SELECT now() - max(started_at) FROM incidents")
            age = cur.fetchone()[0]
            if age is not None and age.days >= 1:
                cur.execute(
                    "UPDATE incidents SET started_at = started_at + %(d)s, "
                    "resolved_at = resolved_at + %(d)s",
                    {"d": age},
                )
                cur.execute("UPDATE alerts SET fired_at = fired_at + %s", (age,))
                cur.execute("UPDATE oncall_logs SET paged_at = paged_at + %s", (age,))
    finally:
        conn.close()
