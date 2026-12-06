"""psycopg3 connection pool with dict rows and the pgvector adapters registered."""
from __future__ import annotations

import logging
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)


def _configure(conn: psycopg.Connection[Any]) -> None:
    """Pool `configure` hook: register vector / halfvec, leave the connection idle."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # A fresh database has no `vector` type until 0001_init.sql ran. The repositories
        # do not depend on the adapters (halfvec goes out as a cast text literal and is
        # parsed back from text), so this connection still works.
        log.warning("pgvector types not found; run the migrations before opening the pool")
    conn.commit()   # the pool discards a connection that `configure` leaves in a transaction


def create_pool(
    db_url: str, min_size: int = 1, max_size: int = 10, open_pool: bool = True
) -> ConnectionPool:
    """Pool of connections returning rows as dicts. With open_pool=False nothing connects
    until the caller runs `pool.open()` (or uses the pool as a context manager)."""
    return ConnectionPool(
        conninfo=db_url,
        min_size=min_size,
        max_size=max_size,
        open=open_pool,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        name="rawselect",
    )
