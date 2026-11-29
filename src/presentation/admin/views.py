"""Vues SQLAdmin sécurisées pour le corpus, l'audit, les comptes, sessions et paramètres."""

from typing import Any

from sqladmin import ModelView
from starlette.requests import Request

from src.domain.entities.interaction import CitizenInteraction, LegalEscalation
from src.domain.entities.law import LawVersion, LegalArticle, LegalStructure
from src.domain.entities.user import (
    AuditLog,
    AuthToken,
    SecuritySettings,
    User,
    UserRole,
    UserSession,
)


def _is_super_admin_state(request: Request) -> bool:
    """Vérifie de façon synchrone si l'administrateur authentifié est super_admin."""
    return getattr(request.state, "admin_user_role", None) == UserRole.SUPER_ADMIN.value


class LawVersionAdmin(ModelView, model=LawVersion):
    """Vue d'administration des versions du Code du numérique."""

    name = "Version de Loi"
    name_plural = "Versions du Code"
    icon = "fa-solid fa-book"
    column_list = [
        LawVersion.official_reference,
        LawVersion.code_name,
        LawVersion.effective_date,
        LawVersion.is_active,
        LawVersion.created_at,
    ]
    column_searchable_list = [LawVersion.official_reference, LawVersion.code_name]
    column_sortable_list = [LawVersion.effective_date, LawVersion.is_active]
    can_create = True
    can_edit = True
    can_delete = False


class LegalStructureAdmin(ModelView, model=LegalStructure):
    """Vue d'administration de la structure hiérarchique du Code."""

    name = "Structure Juridique"
    name_plural = "Structures (Livres/Titres/Chapitres)"
    icon = "fa-solid fa-sitemap"
    column_list = [
        LegalStructure.structure_type,
        LegalStructure.number_label,
        LegalStructure.title,
        LegalStructure.order_index,
    ]
    column_searchable_list = [LegalStructure.title, LegalStructure.number_label]
    can_create = True
    can_edit = True
    can_delete = False


class LegalArticleAdmin(ModelView, model=LegalArticle):
    """Vue d'administration des articles individuels."""

    name = "Article du Code"
    name_plural = "Articles de Loi"
    icon = "fa-solid fa-scale-balanced"
    column_list = [
        LegalArticle.article_number,
        LegalArticle.is_in_force,
        LegalArticle.created_at,
    ]
    column_searchable_list = [LegalArticle.article_number, LegalArticle.full_content]
    column_filters = [LegalArticle.is_in_force]
    can_create = True
    can_edit = True
    can_delete = False


class CitizenInteractionAdmin(ModelView, model=CitizenInteraction):
    """Vue d'audit en lecture seule des questions et réponses posées par les usagers."""

    name = "Interaction Citoyenne"
    name_plural = "Historique des Échanges"
    icon = "fa-solid fa-comments"
    column_list = [
        CitizenInteraction.id,
        CitizenInteraction.channel,
        CitizenInteraction.legal_status,
        CitizenInteraction.confidence_score,
        CitizenInteraction.is_escalated,
        CitizenInteraction.created_at,
    ]
    column_searchable_list = [CitizenInteraction.raw_input, CitizenInteraction.response_text]
    column_filters = [
        CitizenInteraction.channel,
        CitizenInteraction.legal_status,
        CitizenInteraction.is_escalated,
    ]
    can_create = False
    can_edit = False
    can_delete = False


class LegalEscalationAdmin(ModelView, model=LegalEscalation):
    """Vue d'escalade et traitement des cas ambigus par les juristes."""

    name = "Dossier d'Escalade"
    name_plural = "Escalades Juridiques"
    icon = "fa-solid fa-user-shield"
    column_list = [
        LegalEscalation.id,
        LegalEscalation.citizen_contact,
        LegalEscalation.reason,
        LegalEscalation.status,
        LegalEscalation.assigned_jurist,
        LegalEscalation.created_at,
    ]
    column_searchable_list = [LegalEscalation.citizen_contact, LegalEscalation.question_summary]
    column_filters = [LegalEscalation.status, LegalEscalation.reason]
    can_create = False
    can_edit = True
    can_delete = False


class UserAdmin(ModelView, model=User):
    """Vue de gestion des comptes utilisateurs (secrets et hash toujours masqués)."""

    name = "Compte Utilisateur"
    name_plural = "Comptes & Rôles"
    icon = "fa-solid fa-users"
    column_list = [
        User.username,
        User.email,
        User.full_name,
        User.role,
        User.is_active,
        User.email_verified_at,
        User.two_factor_confirmed_at,
        User.last_login_at,
    ]
    column_details_exclude_list = [User.password_hash]
    column_export_exclude_list = [User.password_hash]
    form_excluded_columns = [User.password_hash, User.sessions, User.auth_tokens, User.backup_codes]
    column_searchable_list = [User.email, User.username, User.full_name, User.organization]
    column_filters = [User.role, User.is_active]
    can_create = False
    can_edit = True
    can_delete = False


class UserSessionAdmin(ModelView, model=UserSession):
    """Vue de supervision des sessions actives (empreintes masquées)."""

    name = "Session Utilisateur"
    name_plural = "Sessions"
    icon = "fa-solid fa-key"
    column_list = [
        UserSession.id,
        UserSession.user_id,
        UserSession.session_state,
        UserSession.ip_address,
        UserSession.last_seen_at,
        UserSession.expires_at,
        UserSession.revoked_at,
    ]
    column_details_exclude_list = [UserSession.token_hash, UserSession.csrf_token]
    column_export_exclude_list = [UserSession.token_hash, UserSession.csrf_token]
    can_create = False
    can_edit = False
    can_delete = False


class AuthTokenAdmin(ModelView, model=AuthToken):
    """Vue lecture seule des jetons à usage unique (empreintes masquées)."""

    name = "Jeton Auth"
    name_plural = "Jetons Auth"
    icon = "fa-solid fa-ticket"
    column_list = [
        AuthToken.id,
        AuthToken.user_id,
        AuthToken.purpose,
        AuthToken.expires_at,
        AuthToken.used_at,
        AuthToken.created_at,
    ]
    column_details_exclude_list = [AuthToken.token_hash]
    column_export_exclude_list = [AuthToken.token_hash]
    can_create = False
    can_edit = False
    can_delete = False


class AuditLogAdmin(ModelView, model=AuditLog):
    """Journal d'audit immuable en lecture seule."""

    name = "Journal d'Audit"
    name_plural = "Journaux d'Audit"
    icon = "fa-solid fa-clipboard-list"
    column_list = [
        AuditLog.event_type,
        AuditLog.actor_user_id,
        AuditLog.target_user_id,
        AuditLog.ip_address,
        AuditLog.created_at,
    ]
    column_filters = [AuditLog.event_type]
    can_create = False
    can_edit = False
    can_delete = False


class SecuritySettingsAdmin(ModelView, model=SecuritySettings):
    """Paramètres de sécurité modifiables exclusivement par le super_admin."""

    name = "Politique de Sécurité"
    name_plural = "Politique de Sécurité"
    icon = "fa-solid fa-sliders"
    column_list = [
        SecuritySettings.session_ttl_minutes,
        SecuritySettings.password_min_length,
        SecuritySettings.max_failed_login_attempts,
        SecuritySettings.admin_invite_ttl_minutes,
        SecuritySettings.password_reset_ttl_minutes,
        SecuritySettings.updated_at,
    ]
    can_create = False
    can_edit = True
    can_delete = False

    def is_visible(self, request: Request) -> bool:
        """N'affiche la vue Politique de Sécurité qu'au super_admin."""
        return _is_super_admin_state(request)

    def is_accessible(self, request: Request) -> bool:
        """Restreint l'accès HTTP SQLAdmin au super_admin."""
        return _is_super_admin_state(request)

    async def check_can_edit(self, request: Request, _model: Any) -> bool:
        """Autorise la modification des paramètres uniquement pour super_admin."""
        return _is_super_admin_state(request)
