"""Dépendances d'authentification, isolation des sessions pending, RBAC, CSRF et SQLAdmin."""

from dataclasses import dataclass

import structlog
from fastapi import Depends, Header, HTTPException, Request, Response, status
from sqladmin.authentication import AuthenticationBackend
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import Request as StarletteRequest

from src.application.use_cases.auth_service import AuthService
from src.application.use_cases.security_settings_service import (
    get_security_settings,
    resolve_effective_cookie_secure,
)
from src.core.config import get_settings
from src.core.database import async_session_factory, get_db_session
from src.core.security import safe_equal
from src.domain.entities.user import SecuritySettings, SessionState, User, UserRole, UserSession

logger = structlog.get_logger(__name__)
MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


@dataclass
class AuthContext:
    """Contexte complet de l'utilisateur authentifié et de sa session active."""

    user: User
    session: UserSession
    security_settings: SecuritySettings


def set_session_cookie(
    response: Response,
    *,
    cookie_name: str,
    raw_token: str,
    max_age_seconds: int,
    sec: SecuritySettings,
) -> None:
    """Pose un cookie HttpOnly conforme à la politique SecuritySettings."""
    samesite = sec.session_cookie_samesite
    if samesite not in ("lax", "strict", "none"):
        samesite = "lax"
    response.set_cookie(
        key=cookie_name,
        value=raw_token,
        max_age=max_age_seconds,
        httponly=True,
        secure=resolve_effective_cookie_secure(sec),
        samesite=samesite,  # type: ignore[arg-type]
        domain=sec.session_cookie_domain or None,
        path="/",
    )


def clear_session_cookie(
    response: Response,
    *,
    cookie_name: str,
    sec: SecuritySettings,
) -> None:
    """Supprime proprement un cookie de session."""
    samesite = sec.session_cookie_samesite
    if samesite not in ("lax", "strict", "none"):
        samesite = "lax"
    response.delete_cookie(
        key=cookie_name,
        httponly=True,
        secure=resolve_effective_cookie_secure(sec),
        samesite=samesite,  # type: ignore[arg-type]
        domain=sec.session_cookie_domain or None,
        path="/",
    )


def _enforce_csrf(request: Request, sess: UserSession) -> None:
    if request.method.upper() not in MUTATING_METHODS:
        return
    csrf_header = request.headers.get("X-CSRF-Token", "")
    if not csrf_header or not safe_equal(csrf_header, sess.csrf_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Jeton CSRF manquant ou invalide.",
        )


async def get_current_auth(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> AuthContext:
    """Valide une session ACTIVE complète (post-2FA uniquement) et vérifie le jeton CSRF."""
    sec = await get_security_settings(db)
    raw_token = request.cookies.get(sec.session_cookie_name, "")
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentification requise.",
        )

    service = AuthService()
    validated = await service.validate_session(
        db,
        raw_token=raw_token,
        allowed_states={SessionState.ACTIVE},
        require_verified_and_2fa=True,
    )
    if validated is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session invalide, expirée ou révoquée.",
        )

    user, sess = validated
    _enforce_csrf(request, sess)
    structlog.contextvars.bind_contextvars(
        actor_user_id=str(user.id),
        actor_role=user.role,
    )
    return AuthContext(user=user, session=sess, security_settings=sec)


async def get_pending_2fa_auth(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> AuthContext:
    """Valide exclusivement une session temporaire pending 2FA (sans aucun accès API métier)."""
    sec = await get_security_settings(db)
    raw_token = request.cookies.get(sec.pending_cookie_name, "")
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session d'authentification 2FA absente ou expirée.",
        )

    service = AuthService()
    validated = await service.validate_session(
        db,
        raw_token=raw_token,
        allowed_states={SessionState.PENDING_2FA_ENROLL, SessionState.PENDING_2FA_CHALLENGE},
        require_verified_and_2fa=False,
    )
    if validated is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session 2FA invalide ou expirée. Veuillez vous reconnecter.",
        )

    user, sess = validated
    _enforce_csrf(request, sess)
    return AuthContext(user=user, session=sess, security_settings=sec)


def require_roles(*allowed_roles: UserRole):
    """Fabrique de dépendance FastAPI vérifiant que le rôle de l'utilisateur est autorisé."""
    allowed_values = {r.value for r in allowed_roles}

    async def _dependency(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if auth.user.role not in allowed_values:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permissions insuffisantes pour cette ressource.",
            )
        return auth

    return _dependency


async def require_corpus_admin(
    request: Request,
    x_api_key: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db_session),
) -> AuthContext | None:
    """Autorise soit une clé machine ADMIN_API_KEY (CI/M2M), soit une session admin/super_admin."""
    if x_api_key is not None:
        expected = get_settings().ADMIN_API_KEY
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Clé API d'administration désactivée : ADMIN_API_KEY non configurée.",
            )
        if not safe_equal(x_api_key, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Clé d'administration invalide.",
            )
        return None

    auth = await get_current_auth(request=request, db=db)
    if auth.user.role not in (UserRole.ADMIN.value, UserRole.SUPER_ADMIN.value):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Droits d'administration requis pour modifier le corpus.",
        )
    return auth


class AdminAuth(AuthenticationBackend):
    """Backend SQLAdmin connecté à PostgreSQL exigeant une session active post-2FA (admin/super_admin)."""

    async def login(self, request: StarletteRequest) -> bool:
        """Valide identifiants + code OTP 2FA pour les connexions directes SQLAdmin."""
        form = await request.form()
        identifier = str(form.get("username", "")).strip()
        password = str(form.get("password", ""))
        otp_code = str(form.get("otp_code", "")).strip()

        if not identifier or not password:
            return False

        ip_addr = request.headers.get("X-Real-IP") or (
            request.client.host if request.client else None
        )
        user_agent = request.headers.get("User-Agent")

        service = AuthService()
        async with async_session_factory() as db:
            try:
                step = await service.login(
                    db,
                    identifier=identifier,
                    password=password,
                    remember_me=False,
                    ip_address=ip_addr,
                    user_agent=user_agent,
                )
            except Exception:
                return False

            user: User = step["user"]
            if user.role not in (UserRole.ADMIN.value, UserRole.SUPER_ADMIN.value):
                return False
            if step["status"] != "2fa_required" or not otp_code:
                # Ne jamais contourner la 2FA : exiger la finalisation via /login ou un OTP valide
                return False

            try:
                res = await service.verify_2fa_challenge(
                    db,
                    user=user,
                    pending_session=step["pending_session"],
                    code=otp_code,
                    ip_address=ip_addr,
                    user_agent=user_agent,
                )
            except Exception:
                return False

            request.session.update({"admin_session_token": res["raw_active_token"]})
            return True

    async def logout(self, request: StarletteRequest) -> bool:
        """Révoque la session SQLAdmin en base et ferme le cookie."""
        raw_token = str(request.session.get("admin_session_token", ""))
        if not raw_token:
            async with async_session_factory() as db:
                sec = await get_security_settings(db)
                raw_token = request.cookies.get(sec.session_cookie_name, "")

        if raw_token:
            service = AuthService()
            async with async_session_factory() as db:
                validated = await service.validate_session(
                    db,
                    raw_token=raw_token,
                    allowed_states={SessionState.ACTIVE},
                    require_verified_and_2fa=True,
                )
                if validated is not None:
                    user, sess = validated
                    await service.revoke_session(db, actor=user, target_session_id=sess.id)
        request.session.clear()
        return True

    async def authenticate(self, request: StarletteRequest) -> bool:
        """Vérifie une session ACTIVE (post-2FA) appartenant à un admin ou super_admin."""
        session_fallback = str(request.session.get("admin_session_token", ""))
        if not request.cookies and not session_fallback:
            return False

        async with async_session_factory() as db:
            sec = await get_security_settings(db)
            raw_token = request.cookies.get(sec.session_cookie_name, "") or session_fallback
            if not raw_token:
                return False
            service = AuthService()
            validated = await service.validate_session(
                db,
                raw_token=raw_token,
                allowed_states={SessionState.ACTIVE},
                require_verified_and_2fa=True,
            )
            if validated is None:
                return False
            user, _ = validated
            if user.role not in (UserRole.ADMIN.value, UserRole.SUPER_ADMIN.value):
                return False
            request.state.admin_user_role = user.role
            request.state.admin_user_id = str(user.id)
            return True
