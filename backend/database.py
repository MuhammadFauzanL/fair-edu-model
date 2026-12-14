"""Konfigurasi koneksi SQLite/PostgreSQL, trigger append-only, dan manajemen sesi."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

from backend.config import get_database_url


def create_db_engine(url: str | None = None) -> Engine:
    """Membuat instance SQLAlchemy Engine dengan konfigurasi aman untuk SQLite atau PostgreSQL."""
    db_url = url or get_database_url()
    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {}

    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        connect_args["prepare_threshold"] = None
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_recycle"] = 300
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 5

    eng = create_engine(db_url, connect_args=connect_args, **engine_kwargs)

    if db_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return eng


engine: Engine = create_db_engine()


def install_append_only_triggers(target_engine: Engine) -> None:
    """Memasang trigger SQL pencegah UPDATE/DELETE pada audit_logs dan activity_logs."""
    dialect = target_engine.dialect.name
    with target_engine.begin() as conn:
        if dialect == "sqlite":
            for table_name in ("audit_logs", "activity_logs"):
                conn.execute(
                    text(
                        f"""
                        CREATE TRIGGER IF NOT EXISTS prevent_{table_name}_update
                        BEFORE UPDATE ON {table_name}
                        BEGIN
                            SELECT RAISE(ABORT, 'Tabel {table_name} bersifat append-only dan tidak mengizinkan UPDATE.');
                        END;
                        """
                    )
                )
                conn.execute(
                    text(
                        f"""
                        CREATE TRIGGER IF NOT EXISTS prevent_{table_name}_delete
                        BEFORE DELETE ON {table_name}
                        BEGIN
                            SELECT RAISE(ABORT, 'Tabel {table_name} bersifat append-only dan tidak mengizinkan DELETE.');
                        END;
                        """
                    )
                )
        elif dialect == "postgresql":
            conn.execute(
                text(
                    """
                    CREATE OR REPLACE FUNCTION prevent_append_only_mutation()
                    RETURNS trigger AS $$
                    BEGIN
                        RAISE EXCEPTION 'Tabel % bersifat append-only dan tidak mengizinkan operasi %.', TG_TABLE_NAME, TG_OP;
                    END;
                    $$ LANGUAGE plpgsql;
                    """
                )
            )
            for table_name in ("audit_logs", "activity_logs"):
                conn.execute(
                    text(
                        f"DROP TRIGGER IF EXISTS prevent_{table_name}_mutation ON {table_name}"
                    )
                )
                conn.execute(
                    text(
                        f"""
                        CREATE TRIGGER prevent_{table_name}_mutation
                        BEFORE UPDATE OR DELETE ON {table_name}
                        FOR EACH ROW EXECUTE FUNCTION prevent_append_only_mutation()
                        """
                    )
                )


def init_db(target_engine: Engine | None = None) -> None:
    """Menginisialisasi seluruh 12 tabel SQLModel dan memasang trigger append-only."""
    import backend.models  # noqa: F401 — memastikan seluruh model terdaftar pada metadata

    eng = target_engine or engine
    SQLModel.metadata.create_all(eng)
    install_append_only_triggers(eng)


def get_session() -> Iterator[Session]:
    """Dependency FastAPI untuk menyediakan sesi database per permintaan."""
    with Session(engine) as session:
        yield session
