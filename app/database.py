from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote, urlsplit, urlunsplit

import psycopg
from psycopg import sql
from psycopg.errors import InsufficientPrivilege
from pgvector.psycopg import register_vector

from app.config import get_settings


def _extract_db_name(database_url: str) -> str:
    path = urlsplit(database_url).path.lstrip("/")
    if not path:
        raise RuntimeError("DATABASE_URL inválida: nome do banco não informado.")
    return unquote(path.split("/")[0])


def _build_admin_db_url(database_url: str) -> str:
    parts = urlsplit(database_url)
    return urlunsplit((parts.scheme, parts.netloc, "/postgres", parts.query, parts.fragment))


def _create_database_if_missing(database_url: str) -> None:
    db_name = _extract_db_name(database_url)
    admin_url = _build_admin_db_url(database_url)
    try:
        with psycopg.connect(admin_url, autocommit=True) as admin_conn:
            with admin_conn.cursor() as cur:
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
                if cur.fetchone() is None:
                    cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
    except InsufficientPrivilege as exc:
        raise RuntimeError(
            f"Sem permissão para criar o banco '{db_name}'. "
            "Crie o banco manualmente ou use um usuário com privilégios."
        ) from exc


def _connect_with_auto_create(database_url: str) -> psycopg.Connection:
    try:
        return psycopg.connect(database_url)
    except psycopg.OperationalError as exc:
        message = str(exc).lower()
        if "does not exist" not in message or "database" not in message:
            raise
        _create_database_if_missing(database_url)
        return psycopg.connect(database_url)


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    settings = get_settings()
    with _connect_with_auto_create(settings.database_url) as conn:
        with conn.cursor() as cur:
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except InsufficientPrivilege as exc:
                raise RuntimeError(
                    "Sem permissão para criar a extensão vector. "
                    "Habilite pgvector com um usuário administrador."
                ) from exc
        conn.commit()
        try:
            register_vector(conn)
        except InsufficientPrivilege as exc:
            raise RuntimeError(
                "Sem permissão para registrar o tipo vector. "
                "Conceda permissão para criar extensões ou habilite a extensão pgvector no banco."
            ) from exc
        yield conn


def run_sql_file(path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def execute(query: str, params: tuple[Any, ...] | None = None) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
        conn.commit()


def fetch_all(query: str, params: tuple[Any, ...] | None = None) -> list[tuple[Any, ...]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()
