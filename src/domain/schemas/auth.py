"""Schémas Pydantic v2 pour l'authentification, les invitations, la 2FA, les sessions et le RBAC."""

from typing import Literal

from pydantic import BaseModel, Field

from src.domain.entities.user import UserRole


class LoginRequest(BaseModel):
    """Requête d'authentification initiale (avant étape 2FA)."""

    identifier: str = Field(..., min_length=2, max_length=255, description="Email ou nom d'utilisateur")
    password: str = Field(..., min_length=1, max_length=255)
    remember_me: bool = Field(default=False)


class UserProfileResponse(BaseModel):
    """Profil public/interne de l'utilisateur authentifié."""

    id: str
    username: str
    email: str
    full_name: str | None = None
    phone: str | None = None
    organization: str | None = None
    role: UserRole
    is_active: bool
    email_verified_at: str | None = None
    two_factor_confirmed_at: str | None = None
    last_login_at: str | None = None
    created_at: str


class LoginStepResponse(BaseModel):
    """Réponse de connexion (soit en attente 2FA, soit session active complète)."""

    status: Literal["2fa_enroll_required", "2fa_required", "authenticated"]
    message: str
    user: UserProfileResponse
    session_id: str | None = None
    csrf_token: str | None = None
    expires_at: str | None = None
    dev_otp_code: str | None = None


class TwoFactorVerifyRequest(BaseModel):
    """Soumission d'un code OTP reçu par e-mail ou d'un code de secours."""

    code: str = Field(..., min_length=4, max_length=32)


class TwoFactorEnrollConfirmResponse(BaseModel):
    """Réponse après validation initiale de la 2FA (retourne les codes de secours une seule fois)."""

    status: Literal["authenticated"] = "authenticated"
    message: str
    user: UserProfileResponse
    session_id: str
    csrf_token: str
    expires_at: str
    backup_codes: list[str] = Field(default_factory=list)


class BackupCodesRegenerateRequest(BaseModel):
    """Régénération des codes de secours (requiert confirmation du mot de passe)."""

    current_password: str = Field(..., min_length=1, max_length=255)


class BackupCodesRegenerateResponse(BaseModel):
    """Nouveaux codes de secours générés (affichés une seule fois)."""

    backup_codes: list[str]
    message: str


class UpdateMyProfileRequest(BaseModel):
    """Mise à jour de ses propres coordonnées professionnelles par l'utilisateur connecté."""

    full_name: str = Field(..., min_length=2, max_length=150)
    phone: str | None = Field(default=None, max_length=40)
    organization: str | None = Field(default=None, max_length=150)


class ChangePasswordRequest(BaseModel):
    """Modification du mot de passe depuis l'espace connecté."""

    current_password: str = Field(..., min_length=1, max_length=255)
    new_password: str = Field(..., min_length=8, max_length=255)


class SessionItemResponse(BaseModel):
    """Représentation d'une session applicative persistée."""

    id: str
    user_id: str
    user_email: str | None = None
    user_full_name: str | None = None
    session_state: str
    remember_me: bool
    ip_address: str | None = None
    user_agent: str | None = None
    created_at: str
    last_seen_at: str
    expires_at: str
    revoked_at: str | None = None
    revoked_reason: str | None = None
    is_current: bool = False
    is_active: bool = True


class InvitationVerifyResponse(BaseModel):
    """Statut public de validité d'un jeton d'invitation (sans divulguer l'e-mail complet)."""

    valid: bool
    role: UserRole
    organization: str | None = None
    expires_at: str
    password_min_length: int


class InvitationAcceptRequest(BaseModel):
    """Validation d'une invitation par l'invité qui définit lui-même ses coordonnées et mot de passe."""

    token: str = Field(..., min_length=16, max_length=256)
    email: str = Field(..., min_length=5, max_length=255)
    username: str = Field(..., min_length=3, max_length=100, pattern=r"^[a-zA-Z0-9_.-]+$")
    full_name: str = Field(..., min_length=2, max_length=150)
    phone: str | None = Field(default=None, max_length=40)
    organization: str | None = Field(default=None, max_length=150)
    password: str = Field(..., min_length=8, max_length=255)


class InvitationAcceptResponse(BaseModel):
    """Confirmation d'activation initiale du compte."""

    status: str = "activated"
    message: str
    username: str
    email: str


class PasswordResetRequest(BaseModel):
    """Demande publique de réinitialisation de mot de passe."""

    email: str = Field(..., min_length=5, max_length=255)


class PasswordResetVerifyResponse(BaseModel):
    """Statut public de validité d'un jeton de réinitialisation (sans divulguer l'e-mail)."""

    valid: bool
    expires_at: str
    password_min_length: int


class PasswordResetConfirmRequest(BaseModel):
    """Confirmation de réinitialisation de mot de passe par jeton court."""

    token: str = Field(..., min_length=16, max_length=256)
    email: str = Field(..., min_length=5, max_length=255)
    new_password: str = Field(..., min_length=8, max_length=255)


class AdminUserCreateRequest(BaseModel):
    """Création d'un compte verrouillé par un administrateur (aucun mot de passe fourni)."""

    email: str = Field(..., min_length=5, max_length=255)
    username: str = Field(..., min_length=3, max_length=100, pattern=r"^[a-zA-Z0-9_.-]+$")
    role: UserRole = Field(default=UserRole.PARTNER_JURIST)
    organization: str | None = Field(default=None, max_length=150)
    full_name: str | None = Field(default=None, max_length=150)


class AdminUserUpdateRequest(BaseModel):
    """Mise à jour d'un compte par un administrateur."""

    role: UserRole | None = None
    is_active: bool | None = None
    organization: str | None = Field(default=None, max_length=150)
    full_name: str | None = Field(default=None, max_length=150)


class AdminUserResponse(BaseModel):
    """Fiche complète d'un compte dans le back-office administrateur."""

    id: str
    username: str
    email: str
    full_name: str | None = None
    phone: str | None = None
    organization: str | None = None
    role: UserRole
    is_active: bool
    email_verified_at: str | None = None
    two_factor_confirmed_at: str | None = None
    failed_login_attempts: int = 0
    locked_until: str | None = None
    last_login_at: str | None = None
    created_at: str
    active_sessions_count: int = 0
    has_pending_invite: bool = False


class AdminUserInviteResultResponse(BaseModel):
    """Réponse lors de la création d'un compte ou du renvoi de son invitation e-mail."""

    user: AdminUserResponse
    invitation_sent: bool
    expires_at: str
    message: str
    dev_invitation_url: str | None = None


class SecuritySettingsResponse(BaseModel):
    """Paramètres dynamiques de session et de sécurité gérés par le super_admin."""

    session_cookie_name: str
    pending_cookie_name: str
    session_ttl_minutes: int
    session_remember_ttl_minutes: int
    pending_2fa_ttl_minutes: int
    session_cookie_secure: bool | None = None
    effective_cookie_secure: bool
    session_cookie_samesite: Literal["lax", "strict", "none"]
    session_cookie_domain: str | None = None
    password_min_length: int
    max_failed_login_attempts: int
    login_lockout_minutes: int
    admin_invite_ttl_minutes: int
    password_reset_ttl_minutes: int
    otp_ttl_minutes: int
    rate_limit_auth_per_min: int
    rate_limit_invite_per_min: int
    updated_at: str


class SecuritySettingsUpdateRequest(BaseModel):
    """Mise à jour partielle des paramètres de sécurité (réservée au super_admin)."""

    session_cookie_name: str | None = Field(
        default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"
    )
    pending_cookie_name: str | None = Field(
        default=None, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"
    )
    session_ttl_minutes: int | None = Field(default=None, ge=15, le=43200)
    session_remember_ttl_minutes: int | None = Field(default=None, ge=60, le=129600)
    pending_2fa_ttl_minutes: int | None = Field(default=None, ge=3, le=60)
    session_cookie_secure: bool | None = None
    clear_cookie_secure: bool = False
    session_cookie_samesite: Literal["lax", "strict", "none"] | None = None
    session_cookie_domain: str | None = Field(default=None, max_length=255)
    password_min_length: int | None = Field(default=None, ge=8, le=128)
    max_failed_login_attempts: int | None = Field(default=None, ge=3, le=20)
    login_lockout_minutes: int | None = Field(default=None, ge=1, le=1440)
    admin_invite_ttl_minutes: int | None = Field(default=None, ge=10, le=10080)
    password_reset_ttl_minutes: int | None = Field(default=None, ge=2, le=120)
    otp_ttl_minutes: int | None = Field(default=None, ge=2, le=60)
    rate_limit_auth_per_min: int | None = Field(default=None, ge=3, le=120)
    rate_limit_invite_per_min: int | None = Field(default=None, ge=3, le=120)


class AuditLogItemResponse(BaseModel):
    """Entrée du journal d'audit sécurité."""

    id: str
    event_type: str
    actor_user_id: str | None = None
    actor_email: str | None = None
    target_user_id: str | None = None
    target_email: str | None = None
    ip_address: str | None = None
    user_agent: str | None = None
    details: dict = Field(default_factory=dict)
    created_at: str
