from collections.abc import AsyncGenerator

from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from src.core.config import get_settings

settings = get_settings()


class Base(DeclarativeBase):
    """Classe de base pour tous les modèles SQLAlchemy."""

    pass


# Moteur asynchrone pour les opérations API et RAG
_async_connect_args: dict[str, object] = (
    {"statement_cache_size": 0, "prepared_statement_cache_size": 0}
    if settings.DATABASE_DISABLE_STATEMENT_CACHE
    else {}
)

async_engine = create_async_engine(
    settings.DATABASE_URL,
    connect_args=_async_connect_args,
    echo=settings.DEBUG,
    future=True,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=300,
)

# Fabrique de sessions asynchrones
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)
async_session_factory = AsyncSessionLocal

# Moteur synchrone pour SQLAdmin et les scripts de migration
sync_engine = create_engine(
    settings.DATABASE_SYNC_URL,
    echo=False,
    pool_pre_ping=True,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dépendance FastAPI pour obtenir une session de base de données asynchrone."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    """Initialise l'extension pgvector et synchronise les tables de la base de données."""
    import src.domain.entities.interaction  # noqa: F401
    import src.domain.entities.law  # noqa: F401
    import src.domain.entities.user  # noqa: F401

    async with async_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)

