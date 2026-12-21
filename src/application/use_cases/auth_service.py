"""Service applicatif d'authentification, invitations, 2FA, sessions et RBAC."""

import asyncio
import uuid
from datetime import timedelta
from typing import Any, cast

import structlog
from sqlalchemy import CursorResult, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.application.use_cases.security_settings_service import get_security_settings
from src.core.config import get_settings
from src.core.security import (
    dummy_verify_password,
    generate_backup_codes,
    generate_csprng_password,
    generate_csrf_token,
    generate_opaque_token,
    generate_otp_code,
    hash_opaque_token,
    hash_password,
    safe_equal,
    utcnow_naive,
    verify_password,
)
from src.domain.entities.user import (
    AuditLog,
    AuthToken,
    AuthTokenPurpose,
    SecuritySettings,
    SessionState,
    User,
    UserBackupCode,
    UserRole,
    UserSession,
)
from src.domain.schemas.auth import (
    AdminUserCreateRequest,
    AdminUserResponse,
    AdminUserUpdateRequest,
    AuditLogItemResponse,
    InvitationAcceptRequest,
    PasswordResetConfirmRequest,
    SessionItemResponse,
    UserProfileResponse,
)
from src.infrastructure.email.sender import EmailDeliveryError, EmailSender

logger = structlog.get_logger(__name__)


class AuthServiceError(Exception):
    """Erreur métier levée lors d'une opération d'authentification ou de gouvernance."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def to_user_profile(user: User) -> UserProfileResponse:
    """Convertit une entité User en profil API."""
    return UserProfileResponse(
        id=str(user.id),
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        phone=user.phone,
        organization=user.organization,
        role=UserRole(user.role),
        is_active=user.is_active,
        email_verified_at=user.email_verified_at.isoformat() if user.email_verified_at else None,
        two_factor_confirmed_at=(
            user.two_factor_confirmed_at.isoformat() if user.two_factor_confirmed_at else None
        ),
        last_login_at=user.last_login_at.isoformat() if user.last_login_at else None,
        created_at=user.created_at.isoformat() if user.created_at else "",
    )


def to_session_item(
    sess: UserSession,
    *,
    current_session_id: uuid.UUID | None = None,
    user: User | None = None,
) -> SessionItemResponse:
    """Convertit une entité UserSession en schéma de lecture."""
    now = utcnow_naive()
    is_active = sess.revoked_at is None and sess.expires_at > now
    owner = user or sess.user
    return SessionItemResponse(
        id=str(sess.id),
        user_id=str(sess.user_id),
        user_email=owner.email if owner else None,
        user_full_name=owner.full_name if owner else None,
        session_state=sess.session_state,
        remember_me=sess.remember_me,
        ip_address=sess.ip_address,
        user_agent=sess.user_agent,
        created_at=sess.created_at.isoformat(),
        last_seen_at=sess.last_seen_at.isoformat(),
        expires_at=sess.expires_at.isoformat(),
        revoked_at=sess.revoked_at.isoformat() if sess.revoked_at else None,
        revoked_reason=sess.revoked_reason,
        is_current=current_session_id is not None and sess.id == current_session_id,
        is_active=is_active,
    )


class AuthService:
    """Orchestration sécurisée des comptes, invitations, 2FA, sessions et audits."""

    def __init__(self, email_sender: EmailSender | None = None) -> None:
        self.email_sender = email_sender or EmailSender()

    async def record_audit(
        self,
        session: AsyncSession,
        *,
        event_type: str,
        actor_user_id: uuid.UUID | None = None,
        target_user_id: uuid.UUID | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditLog:
        """Persiste un événement d'audit sécurité en base et dans structlog."""
        entry = AuditLog(
            id=uuid.uuid4(),
            event_type=event_type,
            actor_user_id=actor_user_id,
            target_user_id=target_user_id,
            ip_address=ip_address,
            user_agent=user_agent,
            details=details or {},
            created_at=utcnow_naive(),
        )
        session.add(entry)
        logger.info(
            "audit_event",
            action=event_type,
            actor_user_id=str(actor_user_id) if actor_user_id else None,
            target_user_id=str(target_user_id) if target_user_id else None,
            ip_address=ip_address,
        )
        return entry

    async def _invalidate_unused_tokens(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        purpose: AuthTokenPurpose,
    ) -> None:
        """Invalide tous les jetons encore ouverts pour un couple (utilisateur, finalité)."""
        now = utcnow_naive()
        stmt = (
            update(AuthToken)
            .where(
                AuthToken.user_id == user_id,
                AuthToken.purpose == purpose.value,
                AuthToken.used_at.is_(None),
            )
            .values(used_at=now)
        )
        await session.execute(stmt)

    async def _issue_auth_token(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        purpose: AuthTokenPurpose,
        ttl_minutes: int,
        raw_secret: str | None = None,
        invalidate_existing: bool = True,
    ) -> tuple[str, AuthToken]:
        """Crée et enregistre un jeton haché à usage unique."""
        if invalidate_existing:
            await self._invalidate_unused_tokens(session, user_id=user_id, purpose=purpose)

        if raw_secret is None:
            raw_secret, token_hash = generate_opaque_token()
        else:
            token_hash = hash_opaque_token(raw_secret)

        now = utcnow_naive()
        token_row = AuthToken(
            id=uuid.uuid4(),
            user_id=user_id,
            purpose=purpose.value,
            token_hash=token_hash,
            attempts=0,
            expires_at=now + timedelta(minutes=ttl_minutes),
            created_at=now,
        )
        session.add(token_row)
        return raw_secret, token_row

    async def _consume_token_atomically(
        self,
        session: AsyncSession,
        *,
        token_id: uuid.UUID,
        now: Any,
    ) -> None:
        """Consomme atomiquement un jeton pour prévenir toute condition de course."""
        stmt = (
            update(AuthToken)
            .where(
                AuthToken.id == token_id,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
            .values(used_at=now)
        )
        res = cast(CursorResult[Any], await session.execute(stmt))
        if res.rowcount != 1:
            raise AuthServiceError("Jeton déjà consommé ou expiré.", status_code=400)

    async def _create_user_session(
        self,
        session: AsyncSession,
        *,
        user: User,
        state: SessionState,
        ttl_minutes: int,
        remember_me: bool,
        ip_address: str | None,
        user_agent: str | None,
    ) -> tuple[str, UserSession]:
        """Crée une nouvelle session (pending ou active) persistée en base."""
        raw_token, token_hash = generate_opaque_token()
        now = utcnow_naive()
        user_session = UserSession(
            id=uuid.uuid4(),
            user_id=user.id,
            token_hash=token_hash,
            csrf_token=generate_csrf_token(),
            session_state=state.value,
            remember_me=remember_me,
            ip_address=ip_address,
            user_agent=(user_agent or "")[:512] or None,
            created_at=now,
            last_seen_at=now,
            expires_at=now + timedelta(minutes=ttl_minutes),
        )
        session.add(user_session)
        return raw_token, user_session

    async def revoke_all_user_sessions(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        reason: str,
        exclude_session_id: uuid.UUID | None = None,
    ) -> int:
        """Révoque toutes les sessions actives d'un utilisateur."""
        now = utcnow_naive()
        stmt = (
            update(UserSession)
            .where(UserSession.user_id == user_id, UserSession.revoked_at.is_(None))
            .values(revoked_at=now, revoked_reason=reason)
        )
        if exclude_session_id is not None:
            stmt = stmt.where(UserSession.id != exclude_session_id)
        res = cast(CursorResult[Any], await session.execute(stmt))
        return int(res.rowcount or 0)

    def _build_frontend_link(self, path: str, raw_token: str) -> str:
        base = get_settings().FRONTEND_BASE_URL.rstrip("/")
        return f"{base}{path}?token={raw_token}"

    def _assert_role_management_allowed(self, actor: User, target_role: UserRole) -> None:
        """Vérifie qu'un administrateur ne dépasse pas son niveau de privilèges."""
        if actor.role == UserRole.SUPER_ADMIN.value:
            return
        if actor.role == UserRole.ADMIN.value:
            if target_role in (UserRole.PARTNER_JURIST, UserRole.AUDITOR):
                return
            raise AuthServiceError(
                "Seul un super_admin peut attribuer ou modifier un rôle administrateur.",
                status_code=403,
            )
        raise AuthServiceError("Droits d'administration requis.", status_code=403)

    async def _count_active_super_admins(self, session: AsyncSession) -> int:
        stmt = select(func.count(User.id)).where(
            User.role == UserRole.SUPER_ADMIN.value,
            User.is_active.is_(True),
        )
        res = await session.execute(stmt)
        return int(res.scalar() or 0)

    async def create_user_and_invite(
        self,
        session: AsyncSession,
        *,
        actor: User,
        payload: AdminUserCreateRequest,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> tuple[User, bool, Any, str | None]:
        """Crée un compte verrouillé (zéro mot de passe connu) et envoie une invitation."""
        self._assert_role_management_allowed(actor, payload.role)
        sec = await get_security_settings(session)

        clean_email = payload.email.strip().lower()
        clean_username = payload.username.strip()

        existing_stmt = select(User).where(
            or_(func.lower(User.email) == clean_email, User.username == clean_username)
        )
        existing_res = await session.execute(existing_stmt)
        if existing_res.scalar_one_or_none() is not None:
            raise AuthServiceError(
                "Un compte existe déjà avec cet e-mail ou ce nom d'utilisateur.",
                status_code=409,
            )

        csprng_pw = generate_csprng_password()
        pw_hash = await asyncio.to_thread(hash_password, csprng_pw)
        now = utcnow_naive()
        user = User(
            id=uuid.uuid4(),
            username=clean_username,
            email=clean_email,
            full_name=payload.full_name.strip() if payload.full_name else None,
            organization=payload.organization.strip() if payload.organization else None,
            role=payload.role.value,
            password_hash=pw_hash,
            email_verified_at=None,
            two_factor_confirmed_at=None,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        session.add(user)
        await session.flush()

        raw_token, token_row = await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.ADMIN_INVITE,
            ttl_minutes=sec.admin_invite_ttl_minutes,
            invalidate_existing=False,
        )

        invite_url = self._build_frontend_link("/invitation", raw_token)
        await self.record_audit(
            session,
            event_type="user_created",
            actor_user_id=actor.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"role": user.role, "organization": user.organization},
        )
        await self.record_audit(
            session,
            event_type="invitation_sent",
            actor_user_id=actor.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"purpose": AuthTokenPurpose.ADMIN_INVITE.value},
        )

        try:
            delivery = await self.email_sender.send_invitation_email(
                recipient_email=user.email,
                invitation_url=invite_url,
                role=user.role,
                organization=user.organization,
                expires_minutes=sec.admin_invite_ttl_minutes,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            raise AuthServiceError(str(exc), status_code=503) from exc

        await session.commit()
        await session.refresh(user)

        dev_url = invite_url if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production") else None
        return user, delivery.get("status") == "sent", token_row.expires_at, dev_url

    async def resend_user_invite(
        self,
        session: AsyncSession,
        *,
        actor: User,
        target_user_id: uuid.UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> tuple[User, bool, Any, str | None]:
        """Invalide les anciennes invitations et envoie un nouveau jeton d'activation."""
        user = await session.get(User, target_user_id)
        if user is None:
            raise AuthServiceError("Utilisateur introuvable.", status_code=404)
        self._assert_role_management_allowed(actor, UserRole(user.role))
        if user.email_verified_at is not None:
            raise AuthServiceError("Ce compte a déjà vérifié son e-mail et défini son mot de passe.", status_code=409)

        sec = await get_security_settings(session)
        raw_token, token_row = await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.ADMIN_INVITE,
            ttl_minutes=sec.admin_invite_ttl_minutes,
            invalidate_existing=True,
        )
        invite_url = self._build_frontend_link("/invitation", raw_token)
        await self.record_audit(
            session,
            event_type="invitation_sent",
            actor_user_id=actor.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"resend": True},
        )
        try:
            delivery = await self.email_sender.send_invitation_email(
                recipient_email=user.email,
                invitation_url=invite_url,
                role=user.role,
                organization=user.organization,
                expires_minutes=sec.admin_invite_ttl_minutes,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            raise AuthServiceError(str(exc), status_code=503) from exc

        await session.commit()
        dev_url = invite_url if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production") else None
        return user, delivery.get("status") == "sent", token_row.expires_at, dev_url

    async def verify_invitation_token(
        self,
        session: AsyncSession,
        *,
        raw_token: str,
    ) -> tuple[AuthToken, User, SecuritySettings]:
        """Vérifie qu'un jeton d'invitation est actif et non expiré sans le consommer."""
        sec = await get_security_settings(session)
        now = utcnow_naive()
        stmt = (
            select(AuthToken)
            .options(selectinload(AuthToken.user))
            .where(
                AuthToken.token_hash == hash_opaque_token(raw_token.strip()),
                AuthToken.purpose == AuthTokenPurpose.ADMIN_INVITE.value,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
        )
        res = await session.execute(stmt)
        token_row = res.scalar_one_or_none()
        if token_row is None or token_row.user is None or not token_row.user.is_active:
            raise AuthServiceError("Lien d'invitation invalide ou expiré.", status_code=400)
        return token_row, token_row.user, sec

    async def accept_invitation(
        self,
        session: AsyncSession,
        *,
        payload: InvitationAcceptRequest,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> User:
        """Active un compte invité (e-mail exact, coordonnées propres, consommation atomique)."""
        sec = await get_security_settings(session)
        if len(payload.password) < sec.password_min_length:
            raise AuthServiceError(
                f"Le mot de passe doit contenir au moins {sec.password_min_length} caractères.",
                status_code=400,
            )

        now = utcnow_naive()
        token_hash = hash_opaque_token(payload.token.strip())
        stmt = (
            select(AuthToken)
            .options(selectinload(AuthToken.user))
            .where(
                AuthToken.token_hash == token_hash,
                AuthToken.purpose == AuthTokenPurpose.ADMIN_INVITE.value,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
        )
        res = await session.execute(stmt)
        token_row = res.scalar_one_or_none()
        if token_row is None or token_row.user is None:
            raise AuthServiceError("Lien d'invitation invalide ou expiré.", status_code=400)

        user = token_row.user
        if not user.is_active:
            raise AuthServiceError("Ce compte a été désactivé par un administrateur.", status_code=403)
        if not safe_equal(user.email.lower(), payload.email.strip().lower()):
            raise AuthServiceError(
                "L'adresse e-mail saisie ne correspond pas à cette invitation.",
                status_code=400,
            )

        clean_username = payload.username.strip()
        dup_stmt = select(User.id).where(User.username == clean_username, User.id != user.id)
        if (await session.execute(dup_stmt)).scalar_one_or_none() is not None:
            raise AuthServiceError("Ce nom d'utilisateur est déjà utilisé.", status_code=409)

        # Consommation atomique du jeton
        await self._consume_token_atomically(session, token_id=token_row.id, now=now)

        user.username = clean_username
        user.full_name = payload.full_name.strip()
        user.phone = payload.phone.strip() if payload.phone else None
        if payload.organization is not None:
            user.organization = payload.organization.strip() or None
        user.password_hash = await asyncio.to_thread(hash_password, payload.password)
        user.email_verified_at = now
        user.failed_login_attempts = 0
        user.locked_until = None
        user.updated_at = now

        await self.record_audit(
            session,
            event_type="password_defined",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"source": "admin_invite"},
        )
        await session.commit()
        await session.refresh(user)
        return user

    async def login(
        self,
        session: AsyncSession,
        *,
        identifier: str,
        password: str,
        remember_me: bool = False,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> dict[str, Any]:
        """Étape 1 de connexion : vérifie identifiant/mot de passe et ouvre une session pending 2FA."""
        sec = await get_security_settings(session)
        now = utcnow_naive()
        clean_ident = identifier.strip()

        stmt = select(User).where(
            or_(func.lower(User.email) == clean_ident.lower(), User.username == clean_ident)
        )
        user = (await session.execute(stmt)).scalar_one_or_none()

        if user is None:
            await asyncio.to_thread(dummy_verify_password, password)
            await self.record_audit(
                session,
                event_type="login_failed",
                ip_address=ip_address,
                user_agent=user_agent,
                details={"reason": "unknown_user"},
            )
            await session.commit()
            raise AuthServiceError("Identifiant ou mot de passe incorrect.", status_code=401)

        if user.locked_until is not None and user.locked_until > now:
            await self.record_audit(
                session,
                event_type="login_failed",
                actor_user_id=user.id,
                target_user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"reason": "account_locked"},
            )
            await session.commit()
            raise AuthServiceError(
                "Compte temporairement verrouillé après plusieurs tentatives échouées.",
                status_code=423,
            )

        is_valid_pw = await asyncio.to_thread(verify_password, password, user.password_hash)
        if not is_valid_pw:
            user.failed_login_attempts += 1
            if user.failed_login_attempts >= sec.max_failed_login_attempts:
                user.locked_until = now + timedelta(minutes=sec.login_lockout_minutes)
            await self.record_audit(
                session,
                event_type="login_failed",
                actor_user_id=user.id,
                target_user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"reason": "invalid_password", "attempts": user.failed_login_attempts},
            )
            await session.commit()
            raise AuthServiceError("Identifiant ou mot de passe incorrect.", status_code=401)

        if not user.is_active:
            await self.record_audit(
                session,
                event_type="login_failed",
                actor_user_id=user.id,
                target_user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"reason": "account_disabled"},
            )
            await session.commit()
            raise AuthServiceError("Ce compte est désactivé.", status_code=403)

        if user.email_verified_at is None:
            raise AuthServiceError(
                "Compte non activé. Veuillez utiliser votre lien d'invitation par e-mail.",
                status_code=403,
            )

        user.failed_login_attempts = 0
        user.locked_until = None

        needs_enroll = user.two_factor_confirmed_at is None
        pending_state = (
            SessionState.PENDING_2FA_ENROLL if needs_enroll else SessionState.PENDING_2FA_CHALLENGE
        )
        step_status = "2fa_enroll_required" if needs_enroll else "2fa_required"
        purpose_label = (
            "l'activation de votre double authentification (2FA)"
            if needs_enroll
            else "la validation de votre connexion"
        )

        otp_code = generate_otp_code(6)
        await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.EMAIL_OTP,
            ttl_minutes=sec.otp_ttl_minutes,
            raw_secret=otp_code,
            invalidate_existing=True,
        )

        raw_pending_token, pending_session = await self._create_user_session(
            session,
            user=user,
            state=pending_state,
            ttl_minutes=sec.pending_2fa_ttl_minutes,
            remember_me=remember_me,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        try:
            delivery = await self.email_sender.send_otp_email(
                recipient_email=user.email,
                otp_code=otp_code,
                expires_minutes=sec.otp_ttl_minutes,
                purpose_label=purpose_label,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            raise AuthServiceError(str(exc), status_code=503) from exc

        await session.commit()
        dev_otp = otp_code if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production") else None
        return {
            "status": step_status,
            "raw_pending_token": raw_pending_token,
            "pending_session": pending_session,
            "user": user,
            "sec": sec,
            "dev_otp_code": dev_otp,
        }

    async def resend_2fa_otp(
        self,
        session: AsyncSession,
        *,
        user: User,
        pending_session: UserSession,
    ) -> dict[str, Any]:
        """Régénère et renvoie un code OTP e-mail pour une session pending valide."""
        if pending_session.session_state not in (
            SessionState.PENDING_2FA_ENROLL.value,
            SessionState.PENDING_2FA_CHALLENGE.value,
        ):
            raise AuthServiceError("Session non éligible au renvoi OTP.", status_code=403)

        sec = await get_security_settings(session)
        otp_code = generate_otp_code(6)
        await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.EMAIL_OTP,
            ttl_minutes=sec.otp_ttl_minutes,
            raw_secret=otp_code,
            invalidate_existing=True,
        )
        purpose_label = (
            "l'activation 2FA"
            if pending_session.session_state == SessionState.PENDING_2FA_ENROLL.value
            else "la validation de connexion"
        )
        try:
            delivery = await self.email_sender.send_otp_email(
                recipient_email=user.email,
                otp_code=otp_code,
                expires_minutes=sec.otp_ttl_minutes,
                purpose_label=purpose_label,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            raise AuthServiceError(str(exc), status_code=503) from exc

        await session.commit()
        dev_otp = otp_code if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production") else None
        return {"message": "Un nouveau code de vérification a été envoyé par e-mail.", "dev_otp_code": dev_otp}

    async def _verify_and_consume_otp(
        self,
        session: AsyncSession,
        *,
        user: User,
        code: str,
        now: Any,
    ) -> bool:
        """Tente de valider et consommer atomiquement le dernier OTP e-mail actif."""
        stmt = (
            select(AuthToken)
            .where(
                AuthToken.user_id == user.id,
                AuthToken.purpose == AuthTokenPurpose.EMAIL_OTP.value,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
            .order_by(AuthToken.created_at.desc())
            .limit(1)
        )
        token_row = (await session.execute(stmt)).scalar_one_or_none()
        if token_row is None:
            return False

        if not safe_equal(token_row.token_hash, hash_opaque_token(code.strip())):
            token_row.attempts += 1
            if token_row.attempts >= 5:
                token_row.used_at = now
            return False

        await self._consume_token_atomically(session, token_id=token_row.id, now=now)
        return True

    async def _verify_and_consume_backup_code(
        self,
        session: AsyncSession,
        *,
        user: User,
        code: str,
        now: Any,
    ) -> bool:
        """Tente de valider et consommer atomiquement un code de secours 2FA."""
        normalized = code.strip().upper()
        stmt = select(UserBackupCode).where(
            UserBackupCode.user_id == user.id,
            UserBackupCode.used_at.is_(None),
        )
        rows = list((await session.execute(stmt)).scalars().all())
        for bc in rows:
            if await asyncio.to_thread(verify_password, normalized, bc.code_hash):
                upd = (
                    update(UserBackupCode)
                    .where(UserBackupCode.id == bc.id, UserBackupCode.used_at.is_(None))
                    .values(used_at=now)
                )
                res = cast(CursorResult[Any], await session.execute(upd))
                return res.rowcount == 1
        return False

    async def _create_backup_codes_for_user(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        count: int = 8,
    ) -> list[str]:
        """Supprime les anciens codes de secours et génère une nouvelle série hachée."""
        now = utcnow_naive()
        await session.execute(
            update(UserBackupCode)
            .where(UserBackupCode.user_id == user_id, UserBackupCode.used_at.is_(None))
            .values(used_at=now)
        )
        plain_codes = generate_backup_codes(count)
        for code in plain_codes:
            hashed = await asyncio.to_thread(hash_password, code, 10)
            session.add(
                UserBackupCode(
                    id=uuid.uuid4(),
                    user_id=user_id,
                    code_hash=hashed,
                    created_at=now,
                )
            )
        return plain_codes

    async def confirm_2fa_enrollment(
        self,
        session: AsyncSession,
        *,
        user: User,
        pending_session: UserSession,
        otp_code: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> dict[str, Any]:
        """Finalise la 1ère connexion : valide l'OTP, génère les codes de secours et émet la session active."""
        if pending_session.session_state != SessionState.PENDING_2FA_ENROLL.value:
            raise AuthServiceError("Session non en attente d'enrôlement 2FA.", status_code=403)

        sec = await get_security_settings(session)
        now = utcnow_naive()
        ok = await self._verify_and_consume_otp(session, user=user, code=otp_code, now=now)
        if not ok:
            await self.record_audit(
                session,
                event_type="2fa_challenge_failed",
                actor_user_id=user.id,
                target_user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"stage": "enroll"},
            )
            await session.commit()
            raise AuthServiceError("Code OTP invalide ou expiré.", status_code=401)

        backup_codes = await self._create_backup_codes_for_user(session, user_id=user.id)
        user.two_factor_confirmed_at = now
        user.last_login_at = now

        pending_session.revoked_at = now
        pending_session.revoked_reason = "2fa_enrolled"

        ttl = (
            sec.session_remember_ttl_minutes
            if pending_session.remember_me
            else sec.session_ttl_minutes
        )
        raw_active_token, active_session = await self._create_user_session(
            session,
            user=user,
            state=SessionState.ACTIVE,
            ttl_minutes=ttl,
            remember_me=pending_session.remember_me,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        await self.record_audit(
            session,
            event_type="2fa_enrolled",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"backup_codes_count": len(backup_codes)},
        )
        await self.record_audit(
            session,
            event_type="login_success",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"session_id": str(active_session.id)},
        )
        await session.commit()
        await session.refresh(user)
        return {
            "raw_active_token": raw_active_token,
            "active_session": active_session,
            "user": user,
            "sec": sec,
            "backup_codes": backup_codes,
        }

    async def verify_2fa_challenge(
        self,
        session: AsyncSession,
        *,
        user: User,
        pending_session: UserSession,
        code: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> dict[str, Any]:
        """Valide le challenge 2FA (OTP e-mail ou code de secours) et émet la session active finale."""
        if pending_session.session_state != SessionState.PENDING_2FA_CHALLENGE.value:
            raise AuthServiceError("Session non en attente de vérification 2FA.", status_code=403)

        sec = await get_security_settings(session)
        now = utcnow_naive()
        method_used = "email_otp"
        ok = await self._verify_and_consume_otp(session, user=user, code=code, now=now)
        if not ok:
            method_used = "backup_code"
            ok = await self._verify_and_consume_backup_code(session, user=user, code=code, now=now)

        if not ok:
            await self.record_audit(
                session,
                event_type="2fa_challenge_failed",
                actor_user_id=user.id,
                target_user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"stage": "challenge"},
            )
            await session.commit()
            raise AuthServiceError("Code de vérification invalide ou expiré.", status_code=401)

        user.last_login_at = now
        pending_session.revoked_at = now
        pending_session.revoked_reason = "2fa_verified"

        ttl = (
            sec.session_remember_ttl_minutes
            if pending_session.remember_me
            else sec.session_ttl_minutes
        )
        raw_active_token, active_session = await self._create_user_session(
            session,
            user=user,
            state=SessionState.ACTIVE,
            ttl_minutes=ttl,
            remember_me=pending_session.remember_me,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        await self.record_audit(
            session,
            event_type="2fa_challenge_success",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"method": method_used},
        )
        await self.record_audit(
            session,
            event_type="login_success",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"session_id": str(active_session.id)},
        )
        await session.commit()
        await session.refresh(user)
        return {
            "raw_active_token": raw_active_token,
            "active_session": active_session,
            "user": user,
            "sec": sec,
        }

    async def validate_session(
        self,
        session: AsyncSession,
        *,
        raw_token: str,
        allowed_states: set[SessionState],
        require_verified_and_2fa: bool = True,
    ) -> tuple[User, UserSession] | None:
        """Valide un jeton opaque contre user_sessions et retourne (User, UserSession)."""
        if not raw_token:
            return None
        now = utcnow_naive()
        token_hash = hash_opaque_token(raw_token)
        stmt = (
            select(UserSession)
            .options(selectinload(UserSession.user))
            .where(
                UserSession.token_hash == token_hash,
                UserSession.session_state.in_([s.value for s in allowed_states]),
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > now,
            )
        )
        sess = (await session.execute(stmt)).scalar_one_or_none()
        if sess is None or sess.user is None or not sess.user.is_active:
            return None
        if require_verified_and_2fa and (
            sess.user.email_verified_at is None or sess.user.two_factor_confirmed_at is None
        ):
            return None

        if (now - sess.last_seen_at).total_seconds() >= 60:
            sess.last_seen_at = now
            await session.commit()

        return sess.user, sess

    async def request_password_reset(
        self,
        session: AsyncSession,
        *,
        email: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> str | None:
        """Vérifie l'existence et l'état du compte en base puis envoie le lien de réinitialisation."""
        sec = await get_security_settings(session)
        clean_email = email.strip().lower()
        user = (
            await session.execute(select(User).where(func.lower(User.email) == clean_email))
        ).scalar_one_or_none()

        if user is None:
            logger.warning(
                "password_reset_unknown_email",
                email_domain=clean_email.split("@")[-1] if "@" in clean_email else "",
            )
            raise AuthServiceError(
                "Aucun compte n'est associé à cette adresse e-mail.",
                status_code=404,
            )
        if not user.is_active:
            logger.warning("password_reset_inactive_user", user_id=str(user.id))
            raise AuthServiceError(
                "Ce compte a été désactivé. Contactez un administrateur.",
                status_code=403,
            )
        if user.email_verified_at is None:
            logger.warning("password_reset_unverified_user", user_id=str(user.id))
            raise AuthServiceError(
                "Ce compte n'a pas encore été activé : utilisez votre lien d'invitation initial ou demandez son renvoi.",
                status_code=409,
            )

        raw_token, _ = await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.PASSWORD_RESET,
            ttl_minutes=sec.password_reset_ttl_minutes,
            invalidate_existing=True,
        )
        reset_url = self._build_frontend_link("/reset-password", raw_token)
        await self.record_audit(
            session,
            event_type="password_reset_requested",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        try:
            delivery = await self.email_sender.send_password_reset_email(
                recipient_email=user.email,
                reset_url=reset_url,
                expires_minutes=sec.password_reset_ttl_minutes,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            logger.error("password_reset_email_failed", user_id=str(user.id), error=str(exc))
            raise AuthServiceError(
                "Impossible d'envoyer l'e-mail de réinitialisation pour le moment.",
                status_code=503,
            ) from exc

        await session.commit()
        return (
            reset_url
            if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production")
            else None
        )

    async def admin_send_password_reset(
        self,
        session: AsyncSession,
        *,
        actor: User,
        target_user_id: uuid.UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> str | None:
        """Permet à un administrateur d'envoyer un lien court de reset à un utilisateur."""
        user = await session.get(User, target_user_id)
        if user is None:
            raise AuthServiceError("Utilisateur introuvable.", status_code=404)
        self._assert_role_management_allowed(actor, UserRole(user.role))
        if user.email_verified_at is None:
            raise AuthServiceError(
                "Ce compte n'a pas encore été activé : utilisez le renvoi d'invitation.",
                status_code=409,
            )
        sec = await get_security_settings(session)
        raw_token, _ = await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.PASSWORD_RESET,
            ttl_minutes=sec.password_reset_ttl_minutes,
            invalidate_existing=True,
        )
        reset_url = self._build_frontend_link("/reset-password", raw_token)
        await self.record_audit(
            session,
            event_type="password_reset_requested",
            actor_user_id=actor.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"initiated_by_admin": True},
        )
        try:
            delivery = await self.email_sender.send_password_reset_email(
                recipient_email=user.email,
                reset_url=reset_url,
                expires_minutes=sec.password_reset_ttl_minutes,
            )
        except EmailDeliveryError as exc:
            await session.rollback()
            raise AuthServiceError(str(exc), status_code=503) from exc

        await session.commit()
        return (
            reset_url
            if (delivery.get("status") == "simulated" and get_settings().ENVIRONMENT != "production")
            else None
        )

    async def verify_password_reset_token(
        self,
        session: AsyncSession,
        *,
        raw_token: str,
    ) -> tuple[AuthToken, SecuritySettings]:
        """Vérifie qu'un jeton password_reset est actif et non expiré sans le consommer."""
        sec = await get_security_settings(session)
        now = utcnow_naive()
        stmt = (
            select(AuthToken)
            .options(selectinload(AuthToken.user))
            .where(
                AuthToken.token_hash == hash_opaque_token(raw_token.strip()),
                AuthToken.purpose == AuthTokenPurpose.PASSWORD_RESET.value,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
        )
        token_row = (await session.execute(stmt)).scalar_one_or_none()
        if token_row is None or token_row.user is None or not token_row.user.is_active:
            raise AuthServiceError("Lien de réinitialisation invalide ou expiré.", status_code=400)
        return token_row, sec

    async def confirm_password_reset(
        self,
        session: AsyncSession,
        *,
        payload: PasswordResetConfirmRequest,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> None:
        """Consomme atomiquement un jeton password_reset et révoque toutes les sessions."""
        sec = await get_security_settings(session)
        if len(payload.new_password) < sec.password_min_length:
            raise AuthServiceError(
                f"Le mot de passe doit contenir au moins {sec.password_min_length} caractères.",
                status_code=400,
            )

        now = utcnow_naive()
        stmt = (
            select(AuthToken)
            .options(selectinload(AuthToken.user))
            .where(
                AuthToken.token_hash == hash_opaque_token(payload.token.strip()),
                AuthToken.purpose == AuthTokenPurpose.PASSWORD_RESET.value,
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
        )
        token_row = (await session.execute(stmt)).scalar_one_or_none()
        if token_row is None or token_row.user is None:
            raise AuthServiceError("Lien de réinitialisation invalide ou expiré.", status_code=400)
        if not safe_equal(token_row.user.email.lower(), payload.email.strip().lower()):
            raise AuthServiceError("Adresse e-mail non concordante.", status_code=400)

        await self._consume_token_atomically(session, token_id=token_row.id, now=now)

        user = token_row.user
        user.password_hash = await asyncio.to_thread(hash_password, payload.new_password)
        user.failed_login_attempts = 0
        user.locked_until = None
        user.updated_at = now
        await self.revoke_all_user_sessions(session, user_id=user.id, reason="password_reset")
        await self.record_audit(
            session,
            event_type="password_defined",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"source": "password_reset"},
        )
        await session.commit()

    async def change_password(
        self,
        session: AsyncSession,
        *,
        user: User,
        current_session: UserSession,
        current_password: str,
        new_password: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> int:
        """Modifie le mot de passe d'un utilisateur connecté et révoque ses autres sessions."""
        sec = await get_security_settings(session)
        if len(new_password) < sec.password_min_length:
            raise AuthServiceError(
                f"Le mot de passe doit contenir au moins {sec.password_min_length} caractères.",
                status_code=400,
            )
        ok = await asyncio.to_thread(verify_password, current_password, user.password_hash)
        if not ok:
            raise AuthServiceError("Mot de passe actuel incorrect.", status_code=401)

        user.password_hash = await asyncio.to_thread(hash_password, new_password)
        user.updated_at = utcnow_naive()
        revoked = await self.revoke_all_user_sessions(
            session,
            user_id=user.id,
            reason="password_changed",
            exclude_session_id=current_session.id,
        )
        await self.record_audit(
            session,
            event_type="password_defined",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"source": "change_password", "revoked_other_sessions": revoked},
        )
        await session.commit()
        return revoked

    async def regenerate_backup_codes(
        self,
        session: AsyncSession,
        *,
        user: User,
        current_password: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> list[str]:
        """Régénère 8 nouveaux codes de secours 2FA après confirmation du mot de passe."""
        ok = await asyncio.to_thread(verify_password, current_password, user.password_hash)
        if not ok:
            raise AuthServiceError("Mot de passe actuel incorrect.", status_code=401)
        codes = await self._create_backup_codes_for_user(session, user_id=user.id)
        await self.record_audit(
            session,
            event_type="backup_codes_regenerated",
            actor_user_id=user.id,
            target_user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        await session.commit()
        return codes

    async def update_my_profile(
        self,
        session: AsyncSession,
        *,
        user: User,
        full_name: str,
        phone: str | None,
        organization: str | None,
    ) -> User:
        """Permet à tout utilisateur authentifié d'actualiser ses coordonnées."""
        user.full_name = full_name.strip()
        user.phone = phone.strip() if phone else None
        user.organization = organization.strip() if organization else None
        user.updated_at = utcnow_naive()
        await session.commit()
        await session.refresh(user)
        return user

    async def revoke_session(
        self,
        session: AsyncSession,
        *,
        actor: User,
        target_session_id: uuid.UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> UserSession:
        """Révoque une session spécifique (propriétaire ou admin/super_admin)."""
        stmt = (
            select(UserSession)
            .options(selectinload(UserSession.user))
            .where(UserSession.id == target_session_id)
        )
        target = (await session.execute(stmt)).scalar_one_or_none()
        if target is None:
            raise AuthServiceError("Session introuvable.", status_code=404)

        if target.user_id != actor.id:
            if actor.role not in (UserRole.ADMIN.value, UserRole.SUPER_ADMIN.value):
                raise AuthServiceError("Vous ne pouvez révoquer que vos propres sessions.", status_code=403)
            if target.user is not None:
                self._assert_role_management_allowed(actor, UserRole(target.user.role))

        if target.revoked_at is None:
            target.revoked_at = utcnow_naive()
            target.revoked_reason = "revoked_by_user" if target.user_id == actor.id else "revoked_by_admin"
            await self.record_audit(
                session,
                event_type="session_revoked",
                actor_user_id=actor.id,
                target_user_id=target.user_id,
                ip_address=ip_address,
                user_agent=user_agent,
                details={"session_id": str(target.id)},
            )
            await session.commit()
            await session.refresh(target)
        return target

    async def list_user_sessions(
        self,
        session: AsyncSession,
        *,
        target_user_id: uuid.UUID,
        current_session_id: uuid.UUID | None = None,
        include_revoked: bool = False,
    ) -> list[SessionItemResponse]:
        """Liste les sessions d'un utilisateur (actives par défaut)."""
        stmt = (
            select(UserSession)
            .options(selectinload(UserSession.user))
            .where(
                UserSession.user_id == target_user_id,
                UserSession.session_state == SessionState.ACTIVE.value,
            )
            .order_by(UserSession.last_seen_at.desc())
        )
        if not include_revoked:
            now = utcnow_naive()
            stmt = stmt.where(UserSession.revoked_at.is_(None), UserSession.expires_at > now)
        rows = list((await session.execute(stmt)).scalars().all())
        return [to_session_item(s, current_session_id=current_session_id) for s in rows]

    async def update_user(
        self,
        session: AsyncSession,
        *,
        actor: User,
        target_user_id: uuid.UUID,
        payload: AdminUserUpdateRequest,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> User:
        """Modifie le rôle, le statut actif ou les infos d'un compte avec révocation auto."""
        target = await session.get(User, target_user_id)
        if target is None:
            raise AuthServiceError("Utilisateur introuvable.", status_code=404)

        self._assert_role_management_allowed(actor, UserRole(target.role))
        if payload.role is not None:
            self._assert_role_management_allowed(actor, payload.role)

        if target.id == actor.id:
            if payload.is_active is False:
                raise AuthServiceError("Impossible de désactiver votre propre compte.", status_code=400)
            if payload.role is not None and payload.role.value != target.role:
                raise AuthServiceError("Impossible de modifier votre propre rôle.", status_code=400)

        # Empêcher la suppression/rétrogradation du dernier super_admin actif
        if target.role == UserRole.SUPER_ADMIN.value and (
            payload.is_active is False
            or (payload.role is not None and payload.role != UserRole.SUPER_ADMIN)
        ):
            active_sa = await self._count_active_super_admins(session)
            if active_sa <= 1:
                raise AuthServiceError(
                    "Impossible de désactiver ou rétrograder le dernier super_admin actif.",
                    status_code=409,
                )

        revoke_reason: str | None = None
        if payload.is_active is False and target.is_active:
            revoke_reason = "account_disabled"
        elif payload.role is not None and payload.role.value != target.role:
            revoke_reason = "role_changed"

        if payload.role is not None:
            target.role = payload.role.value
        if payload.is_active is not None:
            target.is_active = payload.is_active
        if payload.organization is not None:
            target.organization = payload.organization.strip() or None
        if payload.full_name is not None:
            target.full_name = payload.full_name.strip() or None
        target.updated_at = utcnow_naive()

        if revoke_reason:
            await self.revoke_all_user_sessions(session, user_id=target.id, reason=revoke_reason)

        await self.record_audit(
            session,
            event_type="user_updated",
            actor_user_id=actor.id,
            target_user_id=target.id,
            ip_address=ip_address,
            user_agent=user_agent,
            details={"role": target.role, "is_active": target.is_active, "revoke_reason": revoke_reason},
        )
        await session.commit()
        await session.refresh(target)
        return target

    async def list_users(
        self,
        session: AsyncSession,
        *,
        role_filter: str | None = None,
        search: str | None = None,
    ) -> list[AdminUserResponse]:
        """Liste les comptes utilisateurs avec compteurs de sessions actives et invitations."""
        stmt = select(User).order_by(User.created_at.desc())
        if role_filter and role_filter.upper() != "ALL":
            stmt = stmt.where(User.role == role_filter.lower())
        if search and search.strip():
            q = f"%{search.strip()}%"
            stmt = stmt.where(
                or_(
                    User.email.ilike(q),
                    User.username.ilike(q),
                    User.full_name.ilike(q),
                    User.organization.ilike(q),
                )
            )
        users = list((await session.execute(stmt)).scalars().all())
        now = utcnow_naive()
        output: list[AdminUserResponse] = []
        for u in users:
            sess_count_res = await session.execute(
                select(func.count(UserSession.id)).where(
                    UserSession.user_id == u.id,
                    UserSession.session_state == SessionState.ACTIVE.value,
                    UserSession.revoked_at.is_(None),
                    UserSession.expires_at > now,
                )
            )
            inv_res = await session.execute(
                select(func.count(AuthToken.id)).where(
                    AuthToken.user_id == u.id,
                    AuthToken.purpose == AuthTokenPurpose.ADMIN_INVITE.value,
                    AuthToken.used_at.is_(None),
                    AuthToken.expires_at > now,
                )
            )
            output.append(
                AdminUserResponse(
                    id=str(u.id),
                    username=u.username,
                    email=u.email,
                    full_name=u.full_name,
                    phone=u.phone,
                    organization=u.organization,
                    role=UserRole(u.role),
                    is_active=u.is_active,
                    email_verified_at=u.email_verified_at.isoformat() if u.email_verified_at else None,
                    two_factor_confirmed_at=(
                        u.two_factor_confirmed_at.isoformat() if u.two_factor_confirmed_at else None
                    ),
                    failed_login_attempts=u.failed_login_attempts,
                    locked_until=u.locked_until.isoformat() if u.locked_until else None,
                    last_login_at=u.last_login_at.isoformat() if u.last_login_at else None,
                    created_at=u.created_at.isoformat(),
                    active_sessions_count=int(sess_count_res.scalar() or 0),
                    has_pending_invite=int(inv_res.scalar() or 0) > 0,
                )
            )
        return output

    async def list_audit_logs(
        self,
        session: AsyncSession,
        *,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogItemResponse]:
        """Retourne les dernières entrées du journal d'audit sécurité."""
        stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(min(limit, 250))
        if event_type and event_type.upper() != "ALL":
            stmt = stmt.where(AuditLog.event_type == event_type)
        rows = list((await session.execute(stmt)).scalars().all())
        user_ids = {
            uid
            for row in rows
            for uid in (row.actor_user_id, row.target_user_id)
            if uid is not None
        }
        email_map: dict[uuid.UUID, str] = {}
        if user_ids:
            u_res = await session.execute(select(User.id, User.email).where(User.id.in_(user_ids)))
            email_map = {row[0]: row[1] for row in u_res.all()}

        return [
            AuditLogItemResponse(
                id=str(r.id),
                event_type=r.event_type,
                actor_user_id=str(r.actor_user_id) if r.actor_user_id else None,
                actor_email=email_map.get(r.actor_user_id) if r.actor_user_id else None,
                target_user_id=str(r.target_user_id) if r.target_user_id else None,
                target_email=email_map.get(r.target_user_id) if r.target_user_id else None,
                ip_address=r.ip_address,
                user_agent=r.user_agent,
                details=r.details or {},
                created_at=r.created_at.isoformat(),
            )
            for r in rows
        ]

    async def bootstrap_super_admin(
        self,
        session: AsyncSession,
        *,
        email: str,
        username: str,
        force: bool = False,
    ) -> tuple[User, str, bool]:
        """Initialise ou promeut le premier super_admin sans mot de passe connu."""
        clean_email = email.strip().lower()
        clean_username = username.strip()

        verified_sa_count = int(
            (
                await session.execute(
                    select(func.count(User.id)).where(
                        User.role == UserRole.SUPER_ADMIN.value,
                        User.email_verified_at.is_not(None),
                    )
                )
            ).scalar()
            or 0
        )
        if verified_sa_count > 0 and not force:
            raise AuthServiceError(
                "Un super_admin actif et vérifié existe déjà (utilisez --force si nécessaire).",
                status_code=409,
            )

        sec = await get_security_settings(session)
        existing_stmt = select(User).where(
            or_(func.lower(User.email) == clean_email, User.username == clean_username)
        )
        user = (await session.execute(existing_stmt)).scalar_one_or_none()
        now = utcnow_naive()

        if user is None:
            pw_hash = await asyncio.to_thread(hash_password, generate_csprng_password())
            user = User(
                id=uuid.uuid4(),
                username=clean_username,
                email=clean_email,
                role=UserRole.SUPER_ADMIN.value,
                organization="Administration LEXBENIN",
                password_hash=pw_hash,
                email_verified_at=None,
                two_factor_confirmed_at=None,
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            session.add(user)
            await session.flush()
        else:
            user.role = UserRole.SUPER_ADMIN.value
            user.is_active = True
            if user.email_verified_at is None:
                user.password_hash = await asyncio.to_thread(hash_password, generate_csprng_password())
            user.updated_at = now

        raw_token, _ = await self._issue_auth_token(
            session,
            user_id=user.id,
            purpose=AuthTokenPurpose.ADMIN_INVITE,
            ttl_minutes=sec.admin_invite_ttl_minutes,
            invalidate_existing=True,
        )
        invite_url = self._build_frontend_link("/invitation", raw_token)
        await self.record_audit(
            session,
            event_type="bootstrap",
            actor_user_id=user.id,
            target_user_id=user.id,
            details={"role": UserRole.SUPER_ADMIN.value, "email": user.email},
        )
        await self.record_audit(
            session,
            event_type="invitation_sent",
            actor_user_id=user.id,
            target_user_id=user.id,
            details={"bootstrap": True},
        )

        sent = False
        if self.email_sender.is_configured:
            delivery = await self.email_sender.send_invitation_email(
                recipient_email=user.email,
                invitation_url=invite_url,
                role=user.role,
                organization=user.organization,
                expires_minutes=sec.admin_invite_ttl_minutes,
            )
            sent = delivery.get("status") == "sent"

        await session.commit()
        await session.refresh(user)
        return user, invite_url, sent
