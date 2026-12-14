"""Konfigurasi koneksi SQLite dan manajemen sesi SQLModel."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH: Path = BASE_DIR / "fairedu.db"


def get_database_url() -> str:
    """Mengambil URL database dari environment variable atau path SQLite bawaan."""
    return os.getenv("FAIREDU_DB_URL", f"sqlite:///{DEFAULT_DB_PATH}")


def create_db_engine(url: str | None = None) -> Engine:
    """Membuat instance SQLAlchemy Engine dengan konfigurasi aman untuk SQLite."""
    db_url = url or get_database_url()
    connect_args: dict[str, object] = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(db_url, connect_args=connect_args)


engine: Engine = create_db_engine()


def init_db(target_engine: Engine | None = None) -> None:
    """Menginisialisasi seluruh tabel SQLModel pada database target."""
    SQLModel.metadata.create_all(target_engine or engine)


def get_session() -> Iterator[Session]:
    """Dependency FastAPI untuk menyediakan sesi database per permintaan."""
    with Session(engine) as session:
        yield session
