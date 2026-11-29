"""Contrôleurs d'administration des comptes, invitations, sessions, audit et paramètres super_admin."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.application.use_cases.auth_service import (
    AuthService,
    AuthServiceError,
    to_user_profile,
)
from src.application.use_cases.security_settings_service import (
    SecuritySettingsError,
    get_security_settings,
    to_security_settings_response,
    update_security_settings,
)
from src.core.database import get_db_session
from src.domain.entities.user import UserRole
from src.domain.schemas.auth import (
    AdminUserCreateRequest,
    AdminUserInviteResultResponse,
    AdminUserResponse,
    AdminUserUpdateRequest,
    AuditLogItemResponse,
    SecuritySettingsResponse,
    SecuritySettingsUpdateRequest,
    SessionItemResponse,
    UserProfileResponse,
)
from src.presentation.rate_limit import extract_client_ip
from src.presentation.security import (
    AuthContext,
    require_roles,
    set_session_cookie,
)

router = APIRouter(prefix="/admin", tags=["Administration Comptes & Sécurité"])

ADMIN_ONLY = Depends(require_roles(UserRole.SUPER_ADMIN, UserRole.ADMIN))
SUPER_ADMIN_ONLY = Depends(require_roles(UserRole.SUPER_ADMIN))


def _client_meta(request: Request) -> tuple[str | None, str | None]:
    return extract_client_ip(request), request.headers.get("User-Agent")


@router.get(
    "/users",
    response_model=list[AdminUserResponse],
    summary="Liste les comptes administrateurs et partenaires",
)
async def list_users(
    role_filter: str | None = Query(default=None),
    search: str | None = Query(default=None),
    _auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> list[AdminUserResponse]:
    service = AuthService()
    return await service.list_users(db, role_filter=role_filter, search=search)


@router.post(
    "/users",
    response_model=AdminUserInviteResultResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Crée un compte verrouillé (zéro mot de passe) et envoie son invitation e-mail",
)
async def create_user_and_invite(
    payload: AdminUserCreateRequest,
    request: Request,
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> AdminUserInviteResultResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        user, sent, expires_at, dev_url = await service.create_user_and_invite(
            db,
            actor=auth.user,
            payload=payload,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    users_list = await service.list_users(db, search=user.email)
    user_resp = next(
        (u for u in users_list if u.id == str(user.id)),
        AdminUserResponse(
            **to_user_profile(user).model_dump(),
            active_sessions_count=0,
            has_pending_invite=True,
        ),
    )
    return AdminUserInviteResultResponse(
        user=user_resp,
        invitation_sent=sent,
        expires_at=expires_at.isoformat(),
        message=(
            "Compte créé verrouillé et invitation envoyée par e-mail."
            if sent
            else "Compte créé verrouillé (SMTP simulé en développement)."
        ),
        dev_invitation_url=dev_url,
    )


@router.patch(
    "/users/{user_id}",
    response_model=UserProfileResponse,
    summary="Met à jour le rôle, le statut actif ou les infos d'un compte",
)
async def update_user(
    user_id: str,
    payload: AdminUserUpdateRequest,
    request: Request,
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> UserProfileResponse:
    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Identifiant utilisateur invalide.") from err

    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        user = await service.update_user(
            db,
            actor=auth.user,
            target_user_id=parsed_id,
            payload=payload,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return to_user_profile(user)


@router.post(
    "/users/{user_id}/resend-invite",
    response_model=AdminUserInviteResultResponse,
    summary="Invalide l'invitation précédente et renvoie un nouveau lien d'activation",
)
async def resend_user_invite(
    user_id: str,
    request: Request,
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> AdminUserInviteResultResponse:
    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Identifiant utilisateur invalide.") from err

    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        user, sent, expires_at, dev_url = await service.resend_user_invite(
            db,
            actor=auth.user,
            target_user_id=parsed_id,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    users_list = await service.list_users(db, search=user.email)
    user_resp = next(
        (u for u in users_list if u.id == str(user.id)),
        AdminUserResponse(
            **to_user_profile(user).model_dump(),
            active_sessions_count=0,
            has_pending_invite=True,
        ),
    )
    return AdminUserInviteResultResponse(
        user=user_resp,
        invitation_sent=sent,
        expires_at=expires_at.isoformat(),
        message="Nouvelle invitation générée et envoyée." if sent else "Nouvelle invitation (mode dev).",
        dev_invitation_url=dev_url,
    )


@router.post(
    "/users/{user_id}/send-reset",
    summary="Envoie un lien court de réinitialisation de mot de passe à un compte",
)
async def admin_send_password_reset(
    user_id: str,
    request: Request,
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
):
    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Identifiant utilisateur invalide.") from err

    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        dev_url = await service.admin_send_password_reset(
            db,
            actor=auth.user,
            target_user_id=parsed_id,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {
        "status": "ok",
        "message": "Lien de réinitialisation envoyé par e-mail.",
        "dev_reset_url": dev_url,
    }


@router.get(
    "/users/{user_id}/sessions",
    response_model=list[SessionItemResponse],
    summary="Inspecte les sessions actives (et récentes) d'un utilisateur",
)
async def list_target_user_sessions(
    user_id: str,
    include_revoked: bool = Query(default=False),
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> list[SessionItemResponse]:
    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Identifiant utilisateur invalide.") from err

    service = AuthService()
    return await service.list_user_sessions(
        db,
        target_user_id=parsed_id,
        current_session_id=auth.session.id,
        include_revoked=include_revoked,
    )


@router.delete(
    "/sessions/{session_id}",
    summary="Révoque de force une session active d'un utilisateur",
)
async def force_revoke_session(
    session_id: str,
    request: Request,
    auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
):
    try:
        parsed_id = uuid.UUID(session_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Identifiant de session invalide.") from err

    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        target = await service.revoke_session(
            db,
            actor=auth.user,
            target_session_id=parsed_id,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {"status": "ok", "revoked_session_id": str(target.id)}


@router.get(
    "/audit-logs",
    response_model=list[AuditLogItemResponse],
    summary="Consulte le journal d'audit sécurité",
)
async def list_audit_logs(
    event_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=250),
    _auth: AuthContext = ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> list[AuditLogItemResponse]:
    service = AuthService()
    return await service.list_audit_logs(db, event_type=event_type, limit=limit)


@router.get(
    "/security-settings",
    response_model=SecuritySettingsResponse,
    summary="Lit les paramètres dynamiques de session et sécurité (super_admin uniquement)",
)
async def read_security_settings(
    _auth: AuthContext = SUPER_ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> SecuritySettingsResponse:
    sec = await get_security_settings(db)
    return to_security_settings_response(sec)


@router.patch(
    "/security-settings",
    response_model=SecuritySettingsResponse,
    summary="Modifie à chaud la politique de sessions, cookies et sécurité (super_admin uniquement)",
)
async def patch_security_settings(
    payload: SecuritySettingsUpdateRequest,
    request: Request,
    response: Response,
    auth: AuthContext = SUPER_ADMIN_ONLY,
    db: AsyncSession = Depends(get_db_session),
) -> SecuritySettingsResponse:
    ip_addr, user_agent = _client_meta(request)
    try:
        sec, previous = await update_security_settings(
            db,
            payload=payload,
            actor=auth.user,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except SecuritySettingsError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # Si les attributs du cookie actif ont changé, réémettre le cookie courant pour ne pas déconnecter le super_admin
    raw_current = request.cookies.get(str(previous["session_cookie_name"]), "")
    cookie_changed = any(
        [
            previous["session_cookie_name"] != sec.session_cookie_name,
            previous["session_cookie_domain"] != sec.session_cookie_domain,
            previous["session_cookie_samesite"] != sec.session_cookie_samesite,
            previous["session_cookie_secure"] != sec.session_cookie_secure,
        ]
    )
    if raw_current and cookie_changed:
        old_name = str(previous["session_cookie_name"])
        if old_name != sec.session_cookie_name:
            response.delete_cookie(
                key=old_name,
                domain=(
                    str(previous["session_cookie_domain"])
                    if previous["session_cookie_domain"]
                    else None
                ),
                path="/",
            )
        ttl_min = (
            sec.session_remember_ttl_minutes
            if auth.session.remember_me
            else sec.session_ttl_minutes
        )
        set_session_cookie(
            response,
            cookie_name=sec.session_cookie_name,
            raw_token=raw_current,
            max_age_seconds=ttl_min * 60,
            sec=sec,
        )

    return to_security_settings_response(sec)
