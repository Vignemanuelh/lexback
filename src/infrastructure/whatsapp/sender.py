import logging
from typing import Any

import httpx

from src.core.config import get_settings
from src.domain.schemas.rag import LegalQuestionResponse, LegalStatus

logger = logging.getLogger(__name__)
settings = get_settings()


STATUS_EMOJIS: dict[LegalStatus, str] = {
    LegalStatus.AUTORISE: "✅ *En principe autorisé*",
    LegalStatus.INTERDIT: "🚫 *Attention : interdit par la loi*",
    LegalStatus.A_RISQUE: "⚠️ *À risque sur le plan légal*",
    LegalStatus.ZONE_GRISE: "⚖️ *Situation nuancée (zone grise)*",
}

_WHATSAPP_TEXT_MAX_CHARS = 4096
_WHATSAPP_INTERACTIVE_MAX_CHARS = 1024


def _truncate_at_word_boundary(text: str, max_len: int) -> str:
    """Raccourcit un texte sur une limite de mot sans couper un mot ni une apostrophe."""
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    budget = max(1, max_len - 1)
    cut = cleaned[:budget]
    last_space = max(cut.rfind("\n"), cut.rfind(" "))
    if last_space >= budget // 2:
        cut = cut[:last_space]
    return cut.rstrip(" ,;:-'’") + "…"


def _split_whatsapp_text(text: str, max_len: int = _WHATSAPP_TEXT_MAX_CHARS) -> list[str]:
    """Découpe proprement un message texte dépassant 4096 caractères aux frontières de paragraphes/mots."""
    remaining = text.strip()
    if len(remaining) <= max_len:
        return [remaining] if remaining else []

    chunks: list[str] = []
    while len(remaining) > max_len:
        window = remaining[:max_len]
        split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "), window.rfind(" "))
        if split_at < max_len // 3:
            split_at = max_len
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class WhatsAppMessageSender:
    """Service d'expédition de messages via l'API Meta WhatsApp Cloud Graph."""

    def __init__(
        self,
        access_token: str | None = None,
        phone_number_id: str | None = None,
        api_version: str | None = None,
        base_url: str | None = None,
    ):
        self.access_token = (
            settings.WHATSAPP_ACCESS_TOKEN if access_token is None else access_token
        )
        self.phone_number_id = (
            settings.WHATSAPP_PHONE_NUMBER_ID if phone_number_id is None else phone_number_id
        )
        self.api_version = settings.WHATSAPP_API_VERSION if api_version is None else api_version
        self.base_url = settings.WHATSAPP_API_BASE_URL if base_url is None else base_url

    @property
    def messages_endpoint(self) -> str:
        return f"{self.base_url}/{self.api_version}/{self.phone_number_id}/messages"

    def format_conversational_message(self, response: LegalQuestionResponse) -> str:
        """Formate une réponse conversationnelle naturelle sur WhatsApp sans carte administrative."""
        parts = [response.explication_vulgarisee.strip()]
        if response.suggestions:
            parts.append("\nVous pouvez par exemple me demander :")
            for suggestion in response.suggestions[:3]:
                parts.append(f"• _{suggestion.strip()}_")
        return "\n".join(parts)

    def format_legal_message(self, response: LegalQuestionResponse) -> str:
        """Formate la réponse juridique sur WhatsApp dans un style conversationnel fluide et lisible."""
        if response.statut_legal is None:
            return self.format_conversational_message(response)

        status_label = STATUS_EMOJIS.get(
            response.statut_legal, f"*{response.statut_legal.value}*"
        )
        blocks: list[str] = [status_label]

        explanation = (response.explication_vulgarisee or "").strip()
        if explanation:
            blocks.append(explanation)

        advice = (response.conseil_pratique or "").strip()
        if advice:
            blocks.append(f"💡 *En pratique :* {advice}")

        if response.necessite_escalade:
            blocks.append(
                "⚖️ _Cette situation nécessite une analyse au cas par cas : je peux vous "
                "mettre en relation avec un juriste référent si vous le souhaitez._"
            )

        footer_lines: list[str] = []
        if response.articles_cites:
            footer_lines.append(f"📚 _Référence : {', '.join(response.articles_cites)}_")
        disclaimer = (response.avertissement_legal or "").strip().strip("_")
        if disclaimer:
            footer_lines.append(f"ℹ️ _{disclaimer}_")
        if footer_lines:
            blocks.append("\n".join(footer_lines))

        return "\n\n".join(blocks)

    async def _post_text_chunk(self, recipient_phone: str, text: str) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": recipient_phone,
            "type": "text",
            "text": {"preview_url": False, "body": text},
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post(self.messages_endpoint, json=payload, headers=headers)
            res.raise_for_status()
            return res.json()

    async def send_text_message(self, recipient_phone: str, text: str) -> dict[str, Any]:
        """Envoie un ou plusieurs messages texte complets à un usager sans troncature."""
        if not self.access_token or not self.phone_number_id:
            logger.warning(
                "Configuration WhatsApp incomplète (token ou phone_id manquant). Mode simulation actif."
            )
            return {"status": "simulated", "recipient": recipient_phone, "text": text}

        chunks = _split_whatsapp_text(text) or [text]
        last_result: dict[str, Any] = {}
        try:
            for chunk in chunks:
                last_result = await self._post_text_chunk(recipient_phone, chunk)
            return last_result
        except Exception as e:
            logger.error(f"Échec de l'envoi WhatsApp vers {recipient_phone}: {e}")
            raise

    async def send_legal_response(
        self,
        recipient_phone: str,
        response: LegalQuestionResponse,
    ) -> dict[str, Any]:
        """Envoie une réponse juridique conversationnelle sans troncature et n'affiche des boutons que pour l'escalade."""
        formatted_text = self.format_legal_message(response)

        # Sur un échange standard sans escalade, envoyer un message texte naturel pour inviter à poursuivre le fil
        if not response.necessite_escalade:
            return await self.send_text_message(
                recipient_phone=recipient_phone, text=formatted_text
            )

        buttons = [
            {"id": "escalade_juriste", "title": "Parler à un juriste"},
            {"id": "autre_question", "title": "Nouveau sujet"},
        ]

        if self.access_token and self.phone_number_id:
            try:
                if len(formatted_text) <= _WHATSAPP_INTERACTIVE_MAX_CHARS:
                    return await self.send_interactive_buttons(
                        recipient_phone=recipient_phone,
                        body_text=formatted_text,
                        buttons=buttons,
                    )

                # Texte long (> 1024 car.) : envoyer l'analyse complète sans coupure puis la proposition de mise en relation
                await self.send_text_message(
                    recipient_phone=recipient_phone, text=formatted_text
                )
                return await self.send_interactive_buttons(
                    recipient_phone=recipient_phone,
                    body_text="Souhaitez-vous qu'un juriste référent examine votre situation ou changer de sujet ?",
                    buttons=buttons,
                )
            except Exception as e:
                logger.warning(f"Repli sur message texte simple après erreur boutons: {e}")

        return await self.send_text_message(recipient_phone=recipient_phone, text=formatted_text)

    async def send_interactive_buttons(
        self,
        recipient_phone: str,
        body_text: str,
        buttons: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Envoie un message avec boutons de réponse rapide (CTA) sans couper de mots."""
        if not self.access_token or not self.phone_number_id:
            return {"status": "simulated", "recipient": recipient_phone, "buttons": buttons}

        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        action_buttons = [
            {"type": "reply", "reply": {"id": b["id"], "title": b["title"][:20]}}
            for b in buttons[:3]
        ]
        safe_body = _truncate_at_word_boundary(body_text, _WHATSAPP_INTERACTIVE_MAX_CHARS)
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": recipient_phone,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": safe_body},
                "action": {"buttons": action_buttons},
            },
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post(self.messages_endpoint, json=payload, headers=headers)
            res.raise_for_status()
            return res.json()

    async def get_media_url(self, media_id: str) -> str:
        """Récupère l'URL temporaire de téléchargement d'un média depuis Meta Graph API."""
        if not self.access_token:
            logger.warning("Token WhatsApp manquant: URL média simulée.")
            return f"{self.base_url}/{self.api_version}/{media_id}/download_simulated"

        url = f"{self.base_url}/{self.api_version}/{media_id}"
        headers = {"Authorization": f"Bearer {self.access_token}"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.get(url, headers=headers)
                res.raise_for_status()
                data = res.json()
                return data.get("url", "")
        except Exception as e:
            logger.error(f"Erreur lors de la récupération de l'URL média {media_id}: {e}")
            raise

    async def download_media(self, media_id: str) -> bytes:
        """Télécharge le fichier binaire d'un média WhatsApp (audio ou image)."""
        if not self.access_token:
            logger.warning(f"Mode simulation actif pour le téléchargement du média {media_id}.")
            return b"simulated_media_binary_content"

        media_url = await self.get_media_url(media_id)
        if not media_url:
            raise ValueError(f"Impossible d'obtenir l'URL de téléchargement pour le média {media_id}")

        headers = {"Authorization": f"Bearer {self.access_token}"}
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                res = await client.get(media_url, headers=headers)
                res.raise_for_status()
                return res.content
        except Exception as e:
            logger.error(f"Erreur lors du téléchargement binaire du média {media_id}: {e}")
            raise

    async def send_audio_message(
        self,
        recipient_phone: str,
        audio_url: str | None = None,
        audio_id: str | None = None,
    ) -> dict[str, Any]:
        """Envoie un message vocal/audio WhatsApp à l'usager."""
        if not self.access_token or not self.phone_number_id:
            logger.warning("Configuration WhatsApp incomplète. Mode simulation actif pour l'audio.")
            return {"status": "simulated", "recipient": recipient_phone, "type": "audio"}

        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        audio_payload: dict[str, Any] = {}
        if audio_id:
            audio_payload = {"id": audio_id}
        elif audio_url:
            audio_payload = {"link": audio_url}
        else:
            raise ValueError("audio_id ou audio_url doit être fourni pour l'envoi audio.")

        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": recipient_phone,
            "type": "audio",
            "audio": audio_payload,
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.post(self.messages_endpoint, json=payload, headers=headers)
                res.raise_for_status()
                return res.json()
        except Exception as e:
            logger.error(f"Échec de l'envoi audio WhatsApp vers {recipient_phone}: {e}")
            raise

