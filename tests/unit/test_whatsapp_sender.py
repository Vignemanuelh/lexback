from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.domain.schemas.rag import LegalQuestionResponse, LegalStatus
from src.infrastructure.whatsapp.sender import WhatsAppMessageSender


def make_dummy_response(status: LegalStatus, escalate: bool = False) -> LegalQuestionResponse:
    return LegalQuestionResponse(
        interaction_id="uuid-123",
        statut_legal=status,
        articles_cites=["Article 552"],
        explication_vulgarisee="C'est interdit par la loi.",
        conseil_pratique="Ne diffusez pas la photo.",
        avertissement_legal="Outil de vulgarisation.",
        necessite_escalade=escalate,
    )


def test_format_legal_message_nominal():
    sender = WhatsAppMessageSender()
    resp = make_dummy_response(LegalStatus.INTERDIT, escalate=False)
    msg = sender.format_legal_message(resp)

    assert "interdit par la loi" in msg
    assert "Article 552" in msg
    assert "C'est interdit par la loi." in msg
    assert "En pratique :" in msg
    assert "Outil de vulgarisation." in msg
    assert "Qualification juridique :" not in msg
    assert "LEXBENIN — Assistant" not in msg


def test_format_legal_message_with_escalation():
    sender = WhatsAppMessageSender()
    resp = make_dummy_response(LegalStatus.ZONE_GRISE, escalate=True)
    msg = sender.format_legal_message(resp)

    assert "zone grise" in msg.lower()
    assert "juriste référent" in msg


@pytest.mark.asyncio
async def test_send_text_simulated_when_no_credentials():
    sender = WhatsAppMessageSender(access_token="", phone_number_id="")
    result = await sender.send_text_message("22997000000", "Bonjour")
    assert result["status"] == "simulated"
    assert result["recipient"] == "22997000000"


@pytest.mark.asyncio
async def test_send_text_with_api_call():
    sender = WhatsAppMessageSender(access_token="tok_123", phone_number_id="phone_456")

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"messages": [{"id": "wamid.123"}]})
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = await sender.send_text_message("22997000000", "Hello")
        assert "messages" in result
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_send_legal_response_uses_plain_text_without_escalation_and_never_truncates_long_escalation():
    sender = WhatsAppMessageSender(access_token="tok_123", phone_number_id="phone_456")

    # 1. Réponse sans escalade -> message texte conversationnel simple (sans boutons forcés)
    resp_normal = make_dummy_response(LegalStatus.INTERDIT, escalate=False)
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"messages": [{"id": "wamid.txt"}]})
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        await sender.send_legal_response("22997000000", resp_normal)
        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["type"] == "text"

    # 2. Réponse avec escalade > 1024 caractères -> envoie le texte complet + message court à boutons
    long_explanation = " ".join(["Explication juridique détaillée sur le consentement."] * 35)
    resp_long_escalade = LegalQuestionResponse(
        interaction_id="uuid-long",
        statut_legal=LegalStatus.ZONE_GRISE,
        articles_cites=["Article 357", "Article 363"],
        explication_vulgarisee=long_explanation,
        conseil_pratique="Conservez toutes vos preuves.",
        avertissement_legal="Ne remplace pas l'avis d'un avocat.",
        necessite_escalade=True,
    )
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"messages": [{"id": "wamid.btn"}]})
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        await sender.send_legal_response("22997000000", resp_long_escalade)
        assert mock_post.call_count == 2
        first_payload = mock_post.call_args_list[0].kwargs["json"]
        second_payload = mock_post.call_args_list[1].kwargs["json"]
        assert first_payload["type"] == "text"
        assert "Ne remplace pas l'avis d'un avocat." in first_payload["text"]["body"]
        assert second_payload["type"] == "interactive"
        assert len(second_payload["interactive"]["body"]["text"]) <= 1024

    # 3. Réponse avec escalade <= 1024 caractères -> un seul message interactif non tronqué
    resp_short_escalade = make_dummy_response(LegalStatus.ZONE_GRISE, escalate=True)
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"messages": [{"id": "wamid.btn2"}]})
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        await sender.send_legal_response("22997000000", resp_short_escalade)
        mock_post.assert_called_once()
        assert mock_post.call_args.kwargs["json"]["type"] == "interactive"


@pytest.mark.asyncio
async def test_get_media_url_simulated_and_api():
    sender_sim = WhatsAppMessageSender(access_token="", phone_number_id="", api_version="v21.0")
    url = await sender_sim.get_media_url("med_123")
    assert url == "https://graph.facebook.com/v21.0/med_123/download_simulated"

    sender_real = WhatsAppMessageSender(access_token="tok", phone_number_id="phone")
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"url": "https://cdn.whatsapp.net/media_bin"})
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        res_url = await sender_real.get_media_url("med_real")
        assert res_url == "https://cdn.whatsapp.net/media_bin"


@pytest.mark.asyncio
async def test_download_media_simulated_and_api():
    sender_sim = WhatsAppMessageSender(access_token="", phone_number_id="")
    data = await sender_sim.download_media("med_123")
    assert data == b"simulated_media_binary_content"

    sender_real = WhatsAppMessageSender(access_token="tok", phone_number_id="phone")
    with patch.object(sender_real, "get_media_url", new_callable=AsyncMock) as mock_get_url:
        mock_get_url.return_value = "https://cdn.whatsapp.net/media_bin"
        with patch("httpx.AsyncClient.get") as mock_get:
            mock_resp = AsyncMock()
            mock_resp.status_code = 200
            mock_resp.content = b"audio_or_image_binary"
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            downloaded = await sender_real.download_media("med_real")
            assert downloaded == b"audio_or_image_binary"


@pytest.mark.asyncio
async def test_send_audio_message():
    sender_sim = WhatsAppMessageSender(access_token="", phone_number_id="")
    res_sim = await sender_sim.send_audio_message("22997000000", audio_url="https://audio.ogg")
    assert res_sim["status"] == "simulated"

    sender_real = WhatsAppMessageSender(access_token="tok", phone_number_id="phone")
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json = MagicMock(return_value={"messages": [{"id": "wamid.audio"}]})
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        res_real = await sender_real.send_audio_message(
            "22997000000", audio_url="https://audio.ogg"
        )
        assert "messages" in res_real
        mock_post.assert_called_once()


def test_format_conversational_message_and_none_status():
    from src.domain.schemas.rag import InteractionKind

    sender = WhatsAppMessageSender()
    conv = LegalQuestionResponse(
        interaction_id="uuid-conv",
        response_kind=InteractionKind.CONVERSATIONAL,
        statut_legal=None,
        explication_vulgarisee="Bonjour ! Je suis LexBénin.",
        suggestions=["Puis-je publier une photo ?"],
    )
    msg = sender.format_legal_message(conv)
    assert "LEXBENIN — Assistant" not in msg
    assert "Bonjour ! Je suis LexBénin." in msg
    assert "Puis-je publier une photo ?" in msg
    assert "zone grise" not in msg.lower()


@pytest.mark.asyncio
async def test_whatsapp_truncation_and_long_text_splitting():
    from src.infrastructure.whatsapp.sender import (
        _split_whatsapp_text,
        _truncate_at_word_boundary,
    )

    sample = "Le droit béninois interdit de diffuser sans accord l'avis d'un tiers."
    cut = _truncate_at_word_boundary(sample, 40)
    assert len(cut) <= 40
    assert cut.endswith("…")
    assert not cut.endswith("d'…")

    long_text = ("Paragraphe juridique complet pour le citoyen. " * 110).strip()
    chunks = _split_whatsapp_text(long_text, max_len=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)

    sender = WhatsAppMessageSender(access_token="tok_123", phone_number_id="phone_456")
    resp = make_dummy_response(LegalStatus.ZONE_GRISE, escalate=True)
    with (
        patch.object(
            sender,
            "send_interactive_buttons",
            new_callable=AsyncMock,
            side_effect=RuntimeError("400"),
        ),
        patch.object(sender, "send_text_message", new_callable=AsyncMock) as mock_txt,
    ):
        mock_txt.return_value = {"status": "fallback_ok"}
        res = await sender.send_legal_response("22997000000", resp)
        assert res == {"status": "fallback_ok"}
        mock_txt.assert_awaited_once()

