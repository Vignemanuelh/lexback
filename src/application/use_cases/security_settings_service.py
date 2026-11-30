"""Service de lecture et mise à jour des paramètres dynamiques de sécurité (super_admin)."""

from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.security import utcnow_naive
from src.domain.entities.user import AuditLog, SecuritySettings, User
from src.domain.schemas.auth import SecuritySettingsResponse, SecuritySettingsUpdateRequest


class SecuritySettingsError(Exception):
    """Erreur métier sur les paramètres dynamiques de sécurité."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def resolve_effective_cookie_secure(sec: SecuritySettings) -> bool:
    """Résout le drapeau Secure effectif selon la surcharge DB et l'environnement."""
    if sec.session_cookie_secure is not None:
        return sec.session_cookie_secure
    return get_settings().ENVIRONMENT == "production"


def to_security_settings_response(sec: SecuritySettings) -> SecuritySettingsResponse:
    """Convertit l'entité SecuritySettings en schéma de réponse API."""
    samesite = sec.session_cookie_samesite
    if samesite not in ("lax", "strict", "none"):
        samesite = "lax"
    return SecuritySettingsResponse(
        session_cookie_name=sec.session_cookie_name,
        pending_cookie_name=sec.pending_cookie_name,
        session_ttl_minutes=sec.session_ttl_minutes,
        session_remember_ttl_minutes=sec.session_remember_ttl_minutes,
        pending_2fa_ttl_minutes=sec.pending_2fa_ttl_minutes,
        session_cookie_secure=sec.session_cookie_secure,
        effective_cookie_secure=resolve_effective_cookie_secure(sec),
        session_cookie_samesite=samesite,  # type: ignore[arg-type]
        session_cookie_domain=sec.session_cookie_domain,
        password_min_length=sec.password_min_length,
        max_failed_login_attempts=sec.max_failed_login_attempts,
        login_lockout_minutes=sec.login_lockout_minutes,
        admin_invite_ttl_minutes=sec.admin_invite_ttl_minutes,
        password_reset_ttl_minutes=sec.password_reset_ttl_minutes,
        otp_ttl_minutes=sec.otp_ttl_minutes,
        rate_limit_auth_per_min=sec.rate_limit_auth_per_min,
        rate_limit_invite_per_min=sec.rate_limit_invite_per_min,
        updated_at=sec.updated_at.isoformat() if sec.updated_at else "",
    )


async def get_security_settings(session: AsyncSession) -> SecuritySettings:
    """Charge le singleton SecuritySettings depuis la base ou l'initialise depuis Settings."""
    row = await session.get(SecuritySettings, 1)
    if row is not None:
        return row

    cfg = get_settings()
    row = SecuritySettings(
        id=1,
        session_cookie_name=cfg.SESSION_COOKIE_NAME,
        pending_cookie_name=cfg.PENDING_COOKIE_NAME,
        session_ttl_minutes=cfg.SESSION_TTL_MINUTES,
        session_remember_ttl_minutes=cfg.SESSION_REMEMBER_TTL_MINUTES,
        pending_2fa_ttl_minutes=cfg.PENDING_2FA_TTL_MINUTES,
        session_cookie_secure=cfg.SESSION_COOKIE_SECURE,
        session_cookie_samesite=cfg.SESSION_COOKIE_SAMESITE,
        session_cookie_domain=cfg.SESSION_COOKIE_DOMAIN,
        password_min_length=cfg.PASSWORD_MIN_LENGTH,
        max_failed_login_attempts=cfg.MAX_FAILED_LOGIN_ATTEMPTS,
        login_lockout_minutes=cfg.LOGIN_LOCKOUT_MINUTES,
        admin_invite_ttl_minutes=cfg.ADMIN_INVITE_TTL_MINUTES,
        password_reset_ttl_minutes=cfg.PASSWORD_RESET_TTL_MINUTES,
        otp_ttl_minutes=cfg.OTP_TTL_MINUTES,
        rate_limit_auth_per_min=cfg.RATE_LIMIT_AUTH_PER_MIN,
        rate_limit_invite_per_min=cfg.RATE_LIMIT_INVITE_PER_MIN,
        updated_at=utcnow_naive(),
    )
    session.add(row)
    try:
        await session.commit()
        await session.refresh(row)
        return row
    except IntegrityError:
        await session.rollback()
        existing = await session.get(SecuritySettings, 1)
        if existing is not None:
            return existing
        raise


async def update_security_settings(
    session: AsyncSession,
    *,
    payload: SecuritySettingsUpdateRequest,
    actor: User,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[SecuritySettings, dict[str, Any]]:
    """Met à jour les paramètres dynamiques de sécurité (réservé super_admin)."""
    sec = await get_security_settings(session)
    previous: dict[str, Any] = {
        "session_cookie_name": sec.session_cookie_name,
        "pending_cookie_name": sec.pending_cookie_name,
        "session_cookie_domain": sec.session_cookie_domain,
        "session_cookie_samesite": sec.session_cookie_samesite,
        "session_cookie_secure": sec.session_cookie_secure,
    }

    changed_fields: list[str] = []
    scalar_fields = [
        "session_cookie_name",
        "pending_cookie_name",
        "session_ttl_minutes",
        "session_remember_ttl_minutes",
        "pending_2fa_ttl_minutes",
        "session_cookie_samesite",
        "password_min_length",
        "max_failed_login_attempts",
        "login_lockout_minutes",
        "admin_invite_ttl_minutes",
        "password_reset_ttl_minutes",
        "otp_ttl_minutes",
        "rate_limit_auth_per_min",
        "rate_limit_invite_per_min",
    ]
    for field in scalar_fields:
        val = getattr(payload, field)
        if val is not None and getattr(sec, field) != val:
            setattr(sec, field, val)
            changed_fields.append(field)

    if payload.clear_cookie_secure:
        if sec.session_cookie_secure is not None:
            sec.session_cookie_secure = None
            changed_fields.append("session_cookie_secure")
    elif payload.session_cookie_secure is not None and sec.session_cookie_secure != payload.session_cookie_secure:
        sec.session_cookie_secure = payload.session_cookie_secure
        changed_fields.append("session_cookie_secure")

    if payload.session_cookie_domain is not None:
        cleaned_domain = payload.session_cookie_domain.strip() or None
        if sec.session_cookie_domain != cleaned_domain:
            sec.session_cookie_domain = cleaned_domain
            changed_fields.append("session_cookie_domain")

    if sec.session_cookie_name == sec.pending_cookie_name:
        raise SecuritySettingsError(
            "Le nom du cookie actif et du cookie 2FA en attente doivent être distincts."
        )
    if sec.session_remember_ttl_minutes < sec.session_ttl_minutes:
        raise SecuritySettingsError(
            "La durée 'Se souvenir de moi' doit être supérieure ou égale à la durée de session standard."
        )
    if sec.session_cookie_samesite == "none" and not resolve_effective_cookie_secure(sec):
        raise SecuritySettingsError(
            "SameSite=none exige l'activation de SESSION_COOKIE_SECURE."
        )

    sec.updated_by_user_id = actor.id
    sec.updated_at = utcnow_naive()

    audit = AuditLog(
        event_type="security_settings_updated",
        actor_user_id=actor.id,
        target_user_id=None,
        ip_address=ip_address,
        user_agent=user_agent,
        details={"changed_fields": changed_fields},
    )
    session.add(audit)
    await session.commit()
    await session.refresh(sec)
    return sec, previous
