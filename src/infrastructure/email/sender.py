"""Adaptateur d'envoi d'e-mails transactionnels (invitations, reset, OTP 2FA) via SMTP."""

import asyncio
import html
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

import structlog

from src.core.config import get_settings

logger = structlog.get_logger(__name__)


class EmailDeliveryError(RuntimeError):
    """Erreur levée lorsqu'un e-mail critique ne peut pas être délivré en production."""


class EmailSender:
    """Service SMTP asynchrone avec mode simulation automatique en développement."""

    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def is_configured(self) -> bool:
        """Indique si un relais SMTP est configuré."""
        return bool(self.settings.SMTP_HOST.strip())

    def _send_sync(self, msg: EmailMessage) -> None:
        s = self.settings
        if s.SMTP_USE_SSL:
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(s.SMTP_HOST, s.SMTP_PORT, context=context, timeout=15) as server:
                if s.SMTP_USERNAME:
                    server.login(s.SMTP_USERNAME, s.SMTP_PASSWORD)
                server.send_message(msg)
            return

        with smtplib.SMTP(s.SMTP_HOST, s.SMTP_PORT, timeout=15) as server:
            if s.SMTP_USE_TLS:
                server.starttls(context=ssl.create_default_context())
            if s.SMTP_USERNAME:
                server.login(s.SMTP_USERNAME, s.SMTP_PASSWORD)
            server.send_message(msg)

    async def _deliver(
        self,
        *,
        recipient_email: str,
        subject: str,
        text_body: str,
        html_body: str,
        category: str,
    ) -> dict[str, Any]:
        if not self.is_configured:
            if self.settings.ENVIRONMENT == "production":
                logger.error("smtp_non_configure_production", category=category)
                raise EmailDeliveryError(
                    "Service SMTP non configuré en production pour l'envoi d'e-mails."
                )
            logger.warning(
                "email_mode_simulation",
                category=category,
                recipient=recipient_email,
                subject=subject,
            )
            return {"status": "simulated", "recipient": recipient_email, "category": category}

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = f"{self.settings.SMTP_FROM_NAME} <{self.settings.SMTP_FROM_EMAIL}>"
        msg["To"] = recipient_email
        msg.set_content(text_body)
        msg.add_alternative(html_body, subtype="html")

        try:
            await asyncio.to_thread(self._send_sync, msg)
            logger.info("email_envoye", category=category, recipient=recipient_email)
            return {"status": "sent", "recipient": recipient_email, "category": category}
        except Exception as exc:
            logger.error(
                "email_echec_envoi",
                category=category,
                recipient=recipient_email,
                erreur=str(exc),
                exc_info=True,
            )
            raise EmailDeliveryError(f"Échec de l'envoi SMTP ({category}) : {exc!s}") from exc

    async def send_invitation_email(
        self,
        *,
        recipient_email: str,
        invitation_url: str,
        role: str,
        organization: str | None,
        expires_minutes: int,
    ) -> dict[str, Any]:
        """Envoie un lien d'invitation unique sans aucun mot de passe."""
        org_label = organization or "Portail Institutionnel LEXBENIN"
        safe_url = html.escape(invitation_url, quote=True)
        safe_role = html.escape(role)
        safe_org = html.escape(org_label)
        subject = "LEXBENIN — Invitation à activer votre compte institutionnel"
        text_body = (
            f"Bonjour,\n\n"
            f"Un compte ({role}) vous a été attribué sur LEXBENIN ({org_label}).\n"
            f"Pour définir vos coordonnées et votre mot de passe, cliquez sur le lien ci-dessous "
            f"(valable {expires_minutes} minutes, usage unique) :\n\n"
            f"{invitation_url}\n\n"
            f"Par sécurité, aucun mot de passe n'est transmis par e-mail.\n"
        )
        html_body = (
            "<div style='font-family:sans-serif;max-width:560px;margin:auto;padding:24px;"
            "border:1px solid #e5e7eb;border-radius:12px'>"
            "<h2 style='color:#0F2942;margin-top:0'>Activation de votre compte LEXBENIN</h2>"
            f"<p>Un accès <strong>{safe_role}</strong> vous a été préparé pour "
            f"<strong>{safe_org}</strong>.</p>"
            "<p>Cliquez ci-dessous pour renseigner vos coordonnées et définir votre mot de passe "
            f"(lien à usage unique valable <strong>{expires_minutes} minutes</strong>) :</p>"
            f"<p style='margin:24px 0'><a href='{safe_url}' "
            "style='background:#0F2942;color:#ffffff;padding:12px 20px;border-radius:999px;"
            "text-decoration:none;font-weight:600'>Activer mon compte</a></p>"
            "<p style='font-size:12px;color:#525866'>Si vous n'êtes pas à l'origine de cette "
            "demande, ignorez ce message.</p></div>"
        )
        return await self._deliver(
            recipient_email=recipient_email,
            subject=subject,
            text_body=text_body,
            html_body=html_body,
            category="admin_invite",
        )

    async def send_password_reset_email(
        self,
        *,
        recipient_email: str,
        reset_url: str,
        expires_minutes: int,
    ) -> dict[str, Any]:
        """Envoie un lien court de réinitialisation de mot de passe."""
        safe_url = html.escape(reset_url, quote=True)
        subject = "LEXBENIN — Réinitialisation de votre mot de passe"
        text_body = (
            f"Bonjour,\n\n"
            f"Une réinitialisation de mot de passe a été demandée pour votre compte LEXBENIN.\n"
            f"Ce lien est à usage unique et expire dans {expires_minutes} minutes :\n\n"
            f"{reset_url}\n\n"
            f"Si vous n'êtes pas à l'origine de cette demande, ignorez cet e-mail.\n"
        )
        html_body = (
            "<div style='font-family:sans-serif;max-width:560px;margin:auto;padding:24px;"
            "border:1px solid #e5e7eb;border-radius:12px'>"
            "<h2 style='color:#0F2942;margin-top:0'>Réinitialisation du mot de passe</h2>"
            f"<p>Cliquez ci-dessous dans les <strong>{expires_minutes} minutes</strong> pour "
            "choisir un nouveau mot de passe (usage unique) :</p>"
            f"<p style='margin:24px 0'><a href='{safe_url}' "
            "style='background:#0F2942;color:#ffffff;padding:12px 20px;border-radius:999px;"
            "text-decoration:none;font-weight:600'>Réinitialiser mon mot de passe</a></p>"
            "</div>"
        )
        return await self._deliver(
            recipient_email=recipient_email,
            subject=subject,
            text_body=text_body,
            html_body=html_body,
            category="password_reset",
        )

    async def send_otp_email(
        self,
        *,
        recipient_email: str,
        otp_code: str,
        expires_minutes: int,
        purpose_label: str,
    ) -> dict[str, Any]:
        """Envoie un code OTP à usage unique pour la validation 2FA."""
        safe_code = html.escape(otp_code)
        safe_purpose = html.escape(purpose_label)
        subject = f"LEXBENIN — Code de vérification ({otp_code})"
        text_body = (
            f"Bonjour,\n\n"
            f"Voici votre code de vérification à usage unique ({purpose_label}) :\n\n"
            f"    {otp_code}\n\n"
            f"Ce code expire dans {expires_minutes} minutes. Ne le partagez avec personne.\n"
        )
        html_body = (
            "<div style='font-family:sans-serif;max-width:560px;margin:auto;padding:24px;"
            "border:1px solid #e5e7eb;border-radius:12px'>"
            "<h2 style='color:#0F2942;margin-top:0'>Vérification en deux étapes (2FA)</h2>"
            f"<p>Votre code à usage unique pour <strong>{safe_purpose}</strong> :</p>"
            f"<p style='font-family:monospace;font-size:28px;letter-spacing:6px;"
            f"font-weight:700;color:#0F2942;margin:20px 0'>{safe_code}</p>"
            f"<p style='font-size:12px;color:#525866'>Valable {expires_minutes} minutes. "
            "Ne le communiquez jamais.</p></div>"
        )
        return await self._deliver(
            recipient_email=recipient_email,
            subject=subject,
            text_body=text_body,
            html_body=html_body,
            category="email_otp",
        )
