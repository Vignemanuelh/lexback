"""Contrôleurs HTTP d'authentification, invitations, 2FA, reset mot de passe et sessions."""

import uuid

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from src.application.use_cases.auth_service import AuthService, AuthServiceError, to_user_profile
from src.core.database import get_db_session
from src.domain.entities.user import UserRole
from src.domain.schemas.auth import (
    BackupCodesRegenerateRequest,
    BackupCodesRegenerateResponse,
    ChangePasswordRequest,
    InvitationAcceptRequest,
    InvitationAcceptResponse,
    InvitationVerifyResponse,
    LoginRequest,
    LoginStepResponse,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    PasswordResetVerifyResponse,
    SessionItemResponse,
    TwoFactorEnrollConfirmResponse,
    TwoFactorVerifyRequest,
    UpdateMyProfileRequest,
    UserProfileResponse,
)
from src.presentation.rate_limit import extract_client_ip, rate_limit
from src.presentation.security import (
    AuthContext,
    clear_session_cookie,
    get_current_auth,
    get_pending_2fa_auth,
    set_session_cookie,
)

router = APIRouter(prefix="/auth", tags=["Authentification & Sessions"])
logger = structlog.get_logger(__name__)


def _client_meta(request: Request) -> tuple[str | None, str | None]:
    return extract_client_ip(request), request.headers.get("User-Agent")


@router.post(
    "/login",
    response_model=LoginStepResponse,
    summary="Étape 1 : authentification par identifiant/email et mot de passe (ouvre une session pending 2FA)",
    dependencies=[Depends(rate_limit("login", lambda s: s.rate_limit_auth_per_min))],
)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db_session),
) -> LoginStepResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        res = await service.login(
            db,
            identifier=payload.identifier,
            password=payload.password,
            remember_me=payload.remember_me,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    sec = res["sec"]
    pending_session = res["pending_session"]
    clear_session_cookie(response, cookie_name=sec.session_cookie_name, sec=sec)
    set_session_cookie(
        response,
        cookie_name=sec.pending_cookie_name,
        raw_token=res["raw_pending_token"],
        max_age_seconds=sec.pending_2fa_ttl_minutes * 60,
        sec=sec,
    )
    msg = (
        "Enrôlement 2FA requis : saisissez le code de vérification envoyé par e-mail."
        if res["status"] == "2fa_enroll_required"
        else "Validation 2FA requise : saisissez le code envoyé par e-mail ou un code de secours."
    )
    return LoginStepResponse(
        status=res["status"],
        message=msg,
        user=to_user_profile(res["user"]),
        session_id=str(pending_session.id),
        csrf_token=pending_session.csrf_token,
        expires_at=pending_session.expires_at.isoformat(),
        dev_otp_code=res["dev_otp_code"],
    )


@router.post(
    "/2fa/enroll/confirm",
    response_model=TwoFactorEnrollConfirmResponse,
    summary="Finalise l'enrôlement 2FA lors de la 1ère connexion et émet la session active + codes de secours",
    dependencies=[Depends(rate_limit("2fa_enroll", lambda s: s.rate_limit_auth_per_min))],
)
async def confirm_2fa_enrollment(
    payload: TwoFactorVerifyRequest,
    request: Request,
    response: Response,
    pending: AuthContext = Depends(get_pending_2fa_auth),
    db: AsyncSession = Depends(get_db_session),
) -> TwoFactorEnrollConfirmResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        res = await service.confirm_2fa_enrollment(
            db,
            user=pending.user,
            pending_session=pending.session,
            otp_code=payload.code,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    sec = res["sec"]
    active_sess = res["active_session"]
    ttl_min = (
        sec.session_remember_ttl_minutes if active_sess.remember_me else sec.session_ttl_minutes
    )
    clear_session_cookie(response, cookie_name=sec.pending_cookie_name, sec=sec)
    set_session_cookie(
        response,
        cookie_name=sec.session_cookie_name,
        raw_token=res["raw_active_token"],
        max_age_seconds=ttl_min * 60,
        sec=sec,
    )
    return TwoFactorEnrollConfirmResponse(
        message="Double authentification activée. Conservez précieusement vos codes de secours.",
        user=to_user_profile(res["user"]),
        session_id=str(active_sess.id),
        csrf_token=active_sess.csrf_token,
        expires_at=active_sess.expires_at.isoformat(),
        backup_codes=res["backup_codes"],
    )


@router.post(
    "/2fa/challenge",
    response_model=LoginStepResponse,
    summary="Valide le challenge 2FA (OTP e-mail ou code de secours) et émet la session active finale",
    dependencies=[Depends(rate_limit("2fa_challenge", lambda s: s.rate_limit_auth_per_min))],
)
async def verify_2fa_challenge(
    payload: TwoFactorVerifyRequest,
    request: Request,
    response: Response,
    pending: AuthContext = Depends(get_pending_2fa_auth),
    db: AsyncSession = Depends(get_db_session),
) -> LoginStepResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        res = await service.verify_2fa_challenge(
            db,
            user=pending.user,
            pending_session=pending.session,
            code=payload.code,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    sec = res["sec"]
    active_sess = res["active_session"]
    ttl_min = (
        sec.session_remember_ttl_minutes if active_sess.remember_me else sec.session_ttl_minutes
    )
    clear_session_cookie(response, cookie_name=sec.pending_cookie_name, sec=sec)
    set_session_cookie(
        response,
        cookie_name=sec.session_cookie_name,
        raw_token=res["raw_active_token"],
        max_age_seconds=ttl_min * 60,
        sec=sec,
    )
    return LoginStepResponse(
        status="authenticated",
        message="Connexion vérifiée et ouverte.",
        user=to_user_profile(res["user"]),
        session_id=str(active_sess.id),
        csrf_token=active_sess.csrf_token,
        expires_at=active_sess.expires_at.isoformat(),
    )


@router.post(
    "/2fa/resend",
    summary="Renvoie un code OTP par e-mail sur une session 2FA en attente",
    dependencies=[Depends(rate_limit("2fa_resend", lambda s: s.rate_limit_auth_per_min))],
)
async def resend_2fa_otp(
    pending: AuthContext = Depends(get_pending_2fa_auth),
    db: AsyncSession = Depends(get_db_session),
):
    service = AuthService()
    try:
        return await service.resend_2fa_otp(
            db,
            user=pending.user,
            pending_session=pending.session,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get(
    "/invitations/verify",
    response_model=InvitationVerifyResponse,
    summary="Vérifie la validité d'un lien d'invitation avant soumission",
    dependencies=[Depends(rate_limit("invite_verify", lambda s: s.rate_limit_invite_per_min))],
)
async def verify_invitation(
    token: str = Query(..., min_length=16, max_length=256),
    db: AsyncSession = Depends(get_db_session),
) -> InvitationVerifyResponse:
    service = AuthService()
    try:
        token_row, user, sec = await service.verify_invitation_token(db, raw_token=token)
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return InvitationVerifyResponse(
        valid=True,
        role=UserRole(user.role),
        organization=user.organization,
        expires_at=token_row.expires_at.isoformat(),
        password_min_length=sec.password_min_length,
    )


@router.post(
    "/invitations/accept",
    response_model=InvitationAcceptResponse,
    summary="Valide l'invitation (email exact, coordonnées personnelles, mot de passe) et active le compte",
    dependencies=[Depends(rate_limit("invite_accept", lambda s: s.rate_limit_invite_per_min))],
)
async def accept_invitation(
    payload: InvitationAcceptRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> InvitationAcceptResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        user = await service.accept_invitation(
            db,
            payload=payload,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return InvitationAcceptResponse(
        message="Compte activé avec succès. Connectez-vous maintenant pour configurer la 2FA.",
        username=user.username,
        email=user.email,
    )


@router.post(
    "/password-reset/request",
    summary="Demande un lien court de réinitialisation de mot de passe par e-mail",
    dependencies=[Depends(rate_limit("pw_reset_req", lambda s: s.rate_limit_invite_per_min))],
)
async def request_password_reset(
    payload: PasswordResetRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Vérifie le compte en base et envoie le lien de réinitialisation sans masquer les erreurs."""
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        dev_url = await service.request_password_reset(
            db,
            email=payload.email,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception as exc:
        logger.error("erreur_inattendue_password_reset", error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="Impossible de traiter la demande de réinitialisation pour le moment.",
        ) from exc

    resp: dict[str, str | None] = {
        "status": "ok",
        "message": "Un lien de réinitialisation vient d'être envoyé à votre adresse e-mail.",
    }
    if dev_url:
        resp["dev_reset_url"] = dev_url
    return resp


@router.get(
    "/password-reset/verify",
    response_model=PasswordResetVerifyResponse,
    summary="Vérifie la validité d'un lien de réinitialisation avant affichage du formulaire",
    dependencies=[Depends(rate_limit("pw_reset_verify", lambda s: s.rate_limit_invite_per_min))],
)
async def verify_password_reset(
    token: str = Query(..., min_length=16, max_length=256),
    db: AsyncSession = Depends(get_db_session),
) -> PasswordResetVerifyResponse:
    service = AuthService()
    try:
        token_row, sec = await service.verify_password_reset_token(db, raw_token=token)
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return PasswordResetVerifyResponse(
        valid=True,
        expires_at=token_row.expires_at.isoformat(),
        password_min_length=sec.password_min_length,
    )


@router.post(
    "/password-reset/confirm",
    summary="Confirme la réinitialisation du mot de passe via jeton à usage unique",
    dependencies=[Depends(rate_limit("pw_reset_confirm", lambda s: s.rate_limit_invite_per_min))],
)
async def confirm_password_reset(
    payload: PasswordResetConfirmRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        await service.confirm_password_reset(
            db,
            payload=payload,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {
        "status": "ok",
        "message": "Mot de passe réinitialisé. Toutes vos sessions précédentes ont été fermées.",
    }


@router.get(
    "/me",
    response_model=LoginStepResponse,
    summary="Retourne le profil courant et le jeton CSRF de la session active",
)
async def get_me(auth: AuthContext = Depends(get_current_auth)) -> LoginStepResponse:
    return LoginStepResponse(
        status="authenticated",
        message="Session active.",
        user=to_user_profile(auth.user),
        session_id=str(auth.session.id),
        csrf_token=auth.session.csrf_token,
        expires_at=auth.session.expires_at.isoformat(),
    )


@router.patch(
    "/me",
    response_model=UserProfileResponse,
    summary="Met à jour ses propres coordonnées professionnelles",
)
async def update_me(
    payload: UpdateMyProfileRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
) -> UserProfileResponse:
    service = AuthService()
    user = await service.update_my_profile(
        db,
        user=auth.user,
        full_name=payload.full_name,
        phone=payload.phone,
        organization=payload.organization,
    )
    return to_user_profile(user)


@router.post(
    "/change-password",
    summary="Modifie le mot de passe du compte connecté et révoque les autres sessions",
)
async def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
):
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        revoked = await service.change_password(
            db,
            user=auth.user,
            current_session=auth.session,
            current_password=payload.current_password,
            new_password=payload.new_password,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {
        "status": "ok",
        "message": "Mot de passe mis à jour avec succès.",
        "revoked_other_sessions": revoked,
    }


@router.post(
    "/2fa/backup-codes/regenerate",
    response_model=BackupCodesRegenerateResponse,
    summary="Régénère 8 nouveaux codes de secours 2FA",
)
async def regenerate_backup_codes(
    payload: BackupCodesRegenerateRequest,
    request: Request,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
) -> BackupCodesRegenerateResponse:
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    try:
        codes = await service.regenerate_backup_codes(
            db,
            user=auth.user,
            current_password=payload.current_password,
            ip_address=ip_addr,
            user_agent=user_agent,
        )
    except AuthServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return BackupCodesRegenerateResponse(
        backup_codes=codes,
        message="Nouveaux codes de secours générés. Les anciens ont été invalidés.",
    )


@router.post("/logout", summary="Déconnecte et révoque la session courante")
async def logout(
    request: Request,
    response: Response,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
):
    ip_addr, user_agent = _client_meta(request)
    service = AuthService()
    await service.revoke_session(
        db,
        actor=auth.user,
        target_session_id=auth.session.id,
        ip_address=ip_addr,
        user_agent=user_agent,
    )
    clear_session_cookie(response, cookie_name=auth.security_settings.session_cookie_name, sec=auth.security_settings)
    clear_session_cookie(response, cookie_name=auth.security_settings.pending_cookie_name, sec=auth.security_settings)
    return {"status": "ok", "message": "Session fermée."}


@router.post("/logout-all", summary="Révoque toutes les autres sessions (ou toutes les sessions)")
async def logout_all(
    response: Response,
    keep_current: bool = Query(default=True),
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
):
    service = AuthService()
    revoked = await service.revoke_all_user_sessions(
        db,
        user_id=auth.user.id,
        reason="logout_all_by_user",
        exclude_session_id=auth.session.id if keep_current else None,
    )
    await db.commit()
    if not keep_current:
        clear_session_cookie(response, cookie_name=auth.security_settings.session_cookie_name, sec=auth.security_settings)
    return {"status": "ok", "revoked_count": revoked}


@router.get(
    "/sessions",
    response_model=list[SessionItemResponse],
    summary="Liste les sessions actives de l'utilisateur connecté",
)
async def list_my_sessions(
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db_session),
) -> list[SessionItemResponse]:
    service = AuthService()
    return await service.list_user_sessions(
        db,
        target_user_id=auth.user.id,
        current_session_id=auth.session.id,
    )


@router.delete(
    "/sessions/{session_id}",
    summary="Révoque une session spécifique appartenant à l'utilisateur connecté",
)
async def revoke_my_session(
    session_id: str,
    request: Request,
    response: Response,
    auth: AuthContext = Depends(get_current_auth),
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

    if target.id == auth.session.id:
        clear_session_cookie(response, cookie_name=auth.security_settings.session_cookie_name, sec=auth.security_settings)
    return {"status": "ok", "revoked_session_id": str(target.id)}
