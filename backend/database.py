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


def _has_postgres_append_only_triggers(conn: Any) -> bool:
    """Memeriksa secara read-only apakah fungsi dan kedua trigger append-only sudah ada."""
    has_func = conn.execute(
        text("SELECT 1 FROM pg_proc WHERE proname = 'prevent_append_only_mutation' LIMIT 1")
    ).first()
    if has_func is None:
        return False
    existing_triggers = conn.execute(
        text(
            """
            SELECT t.tgname
            FROM pg_trigger t
            JOIN pg_class c ON c.oid = t.tgrelid
            WHERE NOT t.tgisinternal
              AND (
                (c.relname = 'audit_logs' AND t.tgname = 'prevent_audit_logs_mutation')
                OR (c.relname = 'activity_logs' AND t.tgname = 'prevent_activity_logs_mutation')
              )
            """
        )
    ).scalars().all()
    return set(existing_triggers) == {
        "prevent_audit_logs_mutation",
        "prevent_activity_logs_mutation",
    }


def _install_postgres_triggers_on_conn(conn: Any) -> None:
    """Memasang fungsi dan trigger append-only PostgreSQL secara aman dari race condition."""
    if _has_postgres_append_only_triggers(conn):
        return
    conn.execute(text("SELECT pg_advisory_xact_lock(74202601)"))
    if _has_postgres_append_only_triggers(conn):
        return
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
            _install_postgres_triggers_on_conn(conn)


def init_db(target_engine: Engine | None = None) -> None:
    """Menginisialisasi seluruh 12 tabel SQLModel dan memasang trigger append-only."""
    import backend.models  # noqa: F401 — memastikan seluruh model terdaftar pada metadata

    eng = target_engine or engine
    if eng.dialect.name == "postgresql":
        expected_tables = set(SQLModel.metadata.tables.keys())
        with eng.connect() as conn:
            existing_tables = set(
                conn.execute(
                    text(
                        "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
                    )
                )
                .scalars()
                .all()
            )
            if expected_tables.issubset(existing_tables) and _has_postgres_append_only_triggers(conn):
                return
        with eng.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(74202601)"))
            SQLModel.metadata.create_all(bind=conn)
            _install_postgres_triggers_on_conn(conn)
        return

    SQLModel.metadata.create_all(eng)
    install_append_only_triggers(eng)


def get_session() -> Iterator[Session]:
    """Dependency FastAPI untuk menyediakan sesi database per permintaan."""
    with Session(engine) as session:
        yield session
