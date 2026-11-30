"""Entités métier pour les comptes utilisateurs, rôles, invitations, 2FA, sessions et audit."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.core.database import Base
from src.core.security import utcnow_naive


class UserRole(StrEnum):
    """Rôles RBAC officiels de la plateforme LEXBENIN."""

    SUPER_ADMIN = "super_admin"
    ADMIN = "admin"
    PARTNER_JURIST = "partner_jurist"
    AUDITOR = "auditor"


class AuthTokenPurpose(StrEnum):
    """Finalité d'un jeton cryptographique à usage unique."""

    ADMIN_INVITE = "admin_invite"
    PASSWORD_RESET = "password_reset"
    EMAIL_OTP = "email_otp"


class SessionState(StrEnum):
    """Cycle de vie d'une session utilisateur (isolation stricte avant validation 2FA)."""

    PENDING_2FA_ENROLL = "pending_2fa_enroll"
    PENDING_2FA_CHALLENGE = "pending_2fa_challenge"
    ACTIVE = "active"


class User(Base):
    """Compte administrateur ou partenaire juridique (zéro mot de passe connu à la création)."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str | None] = mapped_column(String(150), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(40), nullable=True)
    organization: Mapped[str | None] = mapped_column(String(150), nullable=True)
    role: Mapped[str] = mapped_column(
        String(30), default=UserRole.PARTNER_JURIST.value, nullable=False, index=True
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    email_verified_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    two_factor_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    failed_login_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow_naive, onupdate=utcnow_naive, nullable=False
    )

    sessions: Mapped[list["UserSession"]] = relationship(
        "UserSession", back_populates="user", cascade="all, delete-orphan"
    )
    auth_tokens: Mapped[list["AuthToken"]] = relationship(
        "AuthToken", back_populates="user", cascade="all, delete-orphan"
    )
    backup_codes: Mapped[list["UserBackupCode"]] = relationship(
        "UserBackupCode", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User {self.username} role={self.role} active={self.is_active}>"


class AuthToken(Base):
    """Jeton cryptographique à usage unique (invitation admin, reset mot de passe, OTP e-mail)."""

    __tablename__ = "auth_tokens"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    purpose: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="auth_tokens")

    def __repr__(self) -> str:
        return f"<AuthToken {self.purpose} user={self.user_id} used={self.used_at is not None}>"


class UserBackupCode(Base):
    """Code de secours 2FA à usage unique (empreinte bcrypt uniquement)."""

    __tablename__ = "user_backup_codes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    code_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="backup_codes")


class UserSession(Base):
    """Session applicative persistée en base (cookie HttpOnly opaque, état pending ou active)."""

    __tablename__ = "user_sessions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    csrf_token: Mapped[str] = mapped_column(String(128), nullable=False)
    session_state: Mapped[str] = mapped_column(
        String(30), default=SessionState.ACTIVE.value, nullable=False, index=True
    )
    remember_me: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ip_address: Mapped[str | None] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    revoked_reason: Mapped[str | None] = mapped_column(String(100), nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="sessions")

    def __repr__(self) -> str:
        return f"<UserSession {self.id} state={self.session_state} revoked={self.revoked_at is not None}>"


class SecuritySettings(Base):
    """Paramètres dynamiques de session et de sécurité modifiables par le super_admin."""

    __tablename__ = "security_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    session_cookie_name: Mapped[str] = mapped_column(String(64), nullable=False)
    pending_cookie_name: Mapped[str] = mapped_column(String(64), nullable=False)
    session_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    session_remember_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    pending_2fa_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    session_cookie_secure: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    session_cookie_samesite: Mapped[str] = mapped_column(String(10), nullable=False)
    session_cookie_domain: Mapped[str | None] = mapped_column(String(255), nullable=True)
    password_min_length: Mapped[int] = mapped_column(Integer, nullable=False)
    max_failed_login_attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    login_lockout_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    admin_invite_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    password_reset_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    otp_ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    rate_limit_auth_per_min: Mapped[int] = mapped_column(Integer, nullable=False)
    rate_limit_invite_per_min: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow_naive, onupdate=utcnow_naive, nullable=False
    )


class AuditLog(Base):
    """Journal d'audit immuable des événements d'authentification, sécurité et gouvernance."""

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    target_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    ip_address: Mapped[str | None] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow_naive, nullable=False, index=True
    )
