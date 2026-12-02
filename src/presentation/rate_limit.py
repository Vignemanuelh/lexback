"""Limitation de débit (rate-limiting) par IP pour les endpoints sensibles d'authentification."""

import time
from collections import defaultdict, deque
from collections.abc import Callable

import structlog
from fastapi import Depends, HTTPException, Request, status
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from src.application.use_cases.security_settings_service import get_security_settings
from src.core.config import get_settings
from src.core.database import get_db_session
from src.domain.entities.user import SecuritySettings

logger = structlog.get_logger(__name__)

# Repli en mémoire borné lorsque Redis n'est pas joignable (tests / dev local)
_MEMORY_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def reset_memory_rate_limits() -> None:
    """Réinitialise les compteurs en mémoire (utile pour les tests unitaires)."""
    _MEMORY_BUCKETS.clear()


def extract_client_ip(request: Request) -> str:
    """Extrait l'adresse IP client (en tenant compte de X-Real-IP derrière Nginx)."""
    real_ip = request.headers.get("X-Real-IP")
    if real_ip and real_ip.strip():
        return real_ip.strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def _check_redis_limit(key: str, limit: int, window_seconds: int) -> bool | None:
    """Retourne True/False via Redis, ou None si Redis est indisponible."""
    settings = get_settings()
    client: Redis | None = None
    try:
        client = Redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.3, socket_timeout=0.3)
        current = await client.incr(key)
        if current == 1:
            await client.expire(key, window_seconds)
        return int(current) <= limit
    except Exception:
        return None
    finally:
        if client is not None:
            await client.aclose()


def _check_memory_limit(key: str, limit: int, window_seconds: int) -> bool:
    now = time.monotonic()
    bucket = _MEMORY_BUCKETS[key]
    cutoff = now - window_seconds
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()
    if len(bucket) >= limit:
        return False
    bucket.append(now)
    return True


async def _enforce_rate_limit(
    request: Request,
    *,
    scope: str,
    limit: int,
    window_seconds: int,
    detail: str = "Trop de tentatives. Veuillez patienter avant de réessayer.",
) -> None:
    """Applique la vérification Redis/mémoire par IP et lève HTTP 429 si dépassée."""
    safe_limit = max(1, int(limit))
    ip = extract_client_ip(request)
    bucket_key = f"lexbenin:rl:{scope}:{ip}"

    allowed = await _check_redis_limit(bucket_key, limit=safe_limit, window_seconds=window_seconds)
    if allowed is None:
        allowed = _check_memory_limit(bucket_key, limit=safe_limit, window_seconds=window_seconds)

    if not allowed:
        logger.warning("rate_limit_depasse", scope=scope, ip=ip, limit=safe_limit)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
        )


def rate_limit(
    scope: str,
    limit_selector: Callable[[SecuritySettings], int],
    window_seconds: int = 60,
):
    """Fabrique de dépendance FastAPI appliquant un rate-limit dynamique par IP."""

    async def _dependency(
        request: Request,
        db: AsyncSession = Depends(get_db_session),
    ) -> None:
        sec = await get_security_settings(db)
        await _enforce_rate_limit(
            request,
            scope=scope,
            limit=limit_selector(sec),
            window_seconds=window_seconds,
        )

    return _dependency


def rate_limit_static(
    scope: str,
    limit_getter: Callable[[], int],
    window_seconds: int = 60,
    detail: str = "Trop de requêtes. Veuillez patienter avant de réessayer.",
):
    """Fabrique de dépendance rate-limit par IP sans requête DB (adaptée aux endpoints publics)."""

    async def _dependency(request: Request) -> None:
        await _enforce_rate_limit(
            request,
            scope=scope,
            limit=limit_getter(),
            window_seconds=window_seconds,
            detail=detail,
        )

    return _dependency
