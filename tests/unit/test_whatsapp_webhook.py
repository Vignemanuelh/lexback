from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from src.application.use_cases.process_whatsapp_message import ProcessWhatsAppMessageUseCase
from src.domain.schemas.rag import LegalQuestionResponse, LegalStatus
from src.main import app


@pytest.mark.asyncio
async def test_whatsapp_webhook_get_verification_success():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.get(
            "/api/v1/whatsapp/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "lexbenin_webhook_verify_token",
                "hub.challenge": "1158201444",
            },
        )
    assert res.status_code == 200
    assert res.text == "1158201444"


@pytest.mark.asyncio
async def test_whatsapp_webhook_get_verification_forbidden():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.get(
            "/api/v1/whatsapp/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "wrong_token",
                "hub.challenge": "12345",
            },
        )
    assert res.status_code == 403


@pytest.mark.asyncio
async def test_whatsapp_webhook_post_always_returns_200(monkeypatch):
    transport = ASGITransport(app=app)
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "123",
            "changes": [{
                "value": {
                    "messaging_product": "whatsapp",
                    "messages": [{
                        "from": "22997000000",
                        "id": "wamid.123",
                        "type": "text",
                        "text": {"body": "Bonjour"},
                    }],
                },
                "field": "messages",
            }],
        }],
    }
    import hashlib
    import hmac
    import json

    import src.presentation.api.v1.whatsapp_webhook as webhook_mod

    secret = "test_meta_app_secret"
    monkeypatch.setattr(webhook_mod.settings, "WHATSAPP_APP_SECRET", secret)
    raw_body = json.dumps(payload).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    with patch(
        "src.presentation.api.v1.whatsapp_webhook._process_whatsapp_in_background",
        new_callable=AsyncMock,
    ) as mock_bg:
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            res = await ac.post(
                "/api/v1/whatsapp/webhook",
                content=raw_body,
                headers={
                    "Content-Type": "application/json",
                    "X-Hub-Signature-256": f"sha256={sig}",
                },
            )
        assert res.status_code == 200
        assert res.json() == {"status": "ok"}
        mock_bg.assert_called_once()


@pytest.mark.asyncio
async def test_process_whatsapp_text_message():
    mock_ask = MagicMock()
    mock_ask.execute = AsyncMock(
        return_value=LegalQuestionResponse(
            interaction_id="uuid-1",
            statut_legal=LegalStatus.INTERDIT,
            articles_cites=["Article 552"],
            explication_vulgarisee="Interdit",
            conseil_pratique="Conseil",
            avertissement_legal="Legal",
            necessite_escalade=False,
        )
    )
    mock_sender = MagicMock()
    mock_sender.send_legal_response = AsyncMock(return_value={"status": "sent"})
    mock_transcriber = MagicMock()
    mock_vision = MagicMock()

    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=mock_ask,
        whatsapp_sender=mock_sender,
        transcriber=mock_transcriber,
        vision_analyzer=mock_vision,
    )

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "text",
                        "text": {"body": "Puis-je poster une photo sans accord ?"},
                    }]
                }
            }]
        }]
    }

    mock_session = AsyncMock()
    result = await use_case.execute(session=mock_session, payload=payload)

    assert result["status"] == "processed"
    assert result["statut_legal"] == "interdit"
    mock_ask.execute.assert_called_once()
    mock_sender.send_legal_response.assert_called_once()


@pytest.mark.asyncio
async def test_process_whatsapp_audio_message():
    mock_ask = MagicMock()
    mock_ask.execute = AsyncMock(
        return_value=LegalQuestionResponse(
            interaction_id="uuid-2",
            statut_legal=LegalStatus.AUTORISE,
            articles_cites=["Article 577"],
            explication_vulgarisee="Autorisé",
            conseil_pratique="Conseil",
            avertissement_legal="Legal",
            necessite_escalade=False,
        )
    )
    mock_sender = MagicMock()
    mock_sender.download_media = AsyncMock(return_value=b"audio_bytes")
    mock_sender.send_audio_message = AsyncMock(return_value={"status": "sent"})
    mock_sender.send_legal_response = AsyncMock(return_value={"status": "sent"})
    mock_transcriber = MagicMock()
    mock_transcriber.transcribe_bytes = AsyncMock(return_value="Puis-je chiffrer mes emails ?")
    mock_vision = MagicMock()

    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=mock_ask,
        whatsapp_sender=mock_sender,
        transcriber=mock_transcriber,
        vision_analyzer=mock_vision,
    )

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "audio",
                        "audio": {"id": "media-audio-123"},
                    }]
                }
            }]
        }]
    }

    mock_session = AsyncMock()
    result = await use_case.execute(session=mock_session, payload=payload)

    assert result["status"] == "processed"
    mock_sender.download_media.assert_called_once_with("media-audio-123")
    mock_transcriber.transcribe_bytes.assert_called_once()
    mock_ask.execute.assert_called_once()
    mock_sender.send_audio_message.assert_called_once()


@pytest.mark.asyncio
async def test_process_whatsapp_image_message():
    mock_ask = MagicMock()
    mock_ask.execute = AsyncMock(
        return_value=LegalQuestionResponse(
            interaction_id="uuid-3",
            statut_legal=LegalStatus.A_RISQUE,
            articles_cites=["Article 552"],
            explication_vulgarisee="Attention",
            conseil_pratique="Demandez le consentement",
            avertissement_legal="Legal",
            necessite_escalade=False,
        )
    )
    mock_sender = MagicMock()
    mock_sender.download_media = AsyncMock(return_value=b"image_bytes")
    mock_sender.send_legal_response = AsyncMock(return_value={"status": "sent"})
    mock_transcriber = MagicMock()
    mock_vision = MagicMock()
    mock_vision.analyze_image_bytes = AsyncMock(
        return_value={
            "extracted_text": "Texte extrait",
            "formulated_question": "Est-ce légal de publier ceci ?",
            "contains_identifiable_person": True,
            "is_potential_ai_or_manipulated": False,
        }
    )

    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=mock_ask,
        whatsapp_sender=mock_sender,
        transcriber=mock_transcriber,
        vision_analyzer=mock_vision,
    )

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "image",
                        "image": {"id": "media-img-456", "caption": "Capture d'un groupe"},
                    }]
                }
            }]
        }]
    }

    mock_session = AsyncMock()
    result = await use_case.execute(session=mock_session, payload=payload)

    assert result["status"] == "processed"
    mock_sender.download_media.assert_called_once_with("media-img-456")
    mock_vision.analyze_image_bytes.assert_called_once()
    mock_ask.execute.assert_called_once()


@pytest.mark.asyncio
async def test_process_whatsapp_interactive_button_escalation():
    mock_ask = MagicMock()
    mock_sender = MagicMock()
    mock_sender.send_text_message = AsyncMock(return_value={"status": "sent"})
    mock_transcriber = MagicMock()
    mock_vision = MagicMock()

    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=mock_ask,
        whatsapp_sender=mock_sender,
        transcriber=mock_transcriber,
        vision_analyzer=mock_vision,
    )

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "interactive",
                        "interactive": {
                            "button_reply": {"id": "escalade_juriste", "title": "Parler à un juriste"}
                        },
                    }]
                }
            }]
        }]
    }

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_res)
    mock_session.commit = AsyncMock()

    result = await use_case.execute(session=mock_session, payload=payload)

    assert result["status"] == "escalation_acknowledged"
    assert "escalation_id" in result
    mock_session.add.assert_called_once()
    mock_sender.send_text_message.assert_called_once()


@pytest.mark.asyncio
async def test_whatsapp_no_double_hash_consistency():
    """Vérifie que user_hash n'est pas haché deux fois entre WhatsApp et AskLegalQuestionUseCase."""
    from src.application.use_cases.ask_legal_question import AskLegalQuestionUseCase
    from src.core.security import pseudonymize_identifier

    mock_gemini = MagicMock()
    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[])
    mock_guardrail = MagicMock()
    real_ask = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )
    mock_sender = MagicMock()
    mock_sender.send_legal_response = AsyncMock(return_value={"status": "sent"})
    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=real_ask,
        whatsapp_sender=mock_sender,
        transcriber=MagicMock(),
        vision_analyzer=MagicMock(),
    )

    added_entities = []
    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_entities.append(obj))
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    phone = "22997112233"
    expected_hash = pseudonymize_identifier(phone)
    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": phone,
                        "type": "text",
                        "text": {"body": "Question test"},
                    }]
                }
            }]
        }]
    }

    res = await use_case.execute(session=mock_session, payload=payload)
    assert res["user_hash"] == expected_hash
    assert len(added_entities) == 1
    assert added_entities[0].user_hash == expected_hash


@pytest.mark.asyncio
async def test_process_whatsapp_greeting_sends_simple_text_without_verdict():
    from src.application.use_cases.ask_legal_question import AskLegalQuestionUseCase
    from src.domain.schemas.rag import InteractionKind

    mock_gemini = MagicMock()
    mock_search = MagicMock()
    mock_search.search = AsyncMock()
    real_ask = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=MagicMock(),
    )
    mock_sender = MagicMock()
    mock_sender.format_conversational_message.side_effect = (
        lambda r: f"Accueil: {r.explication_vulgarisee}"
    )
    mock_sender.send_text_message = AsyncMock(return_value={"status": "sent"})
    mock_sender.send_legal_response = AsyncMock()
    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=real_ask,
        whatsapp_sender=mock_sender,
        transcriber=MagicMock(),
        vision_analyzer=MagicMock(),
    )

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "text",
                        "text": {"body": "Bonjour"},
                    }]
                }
            }]
        }]
    }

    res = await use_case.execute(session=mock_session, payload=payload)
    assert res["status"] == "processed"
    assert res["response_kind"] == InteractionKind.CONVERSATIONAL.value
    assert res["statut_legal"] is None
    mock_search.search.assert_not_called()
    mock_sender.send_legal_response.assert_not_called()
    mock_sender.send_text_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_whatsapp_autre_question_records_conversation_reset_marker():
    """Vérifie que le bouton 'Autre question' isole le prochain échange via conversation_reset."""
    from src.domain.entities.interaction import CitizenInteraction

    mock_sender = MagicMock()
    mock_sender.send_text_message = AsyncMock(return_value={"status": "sent"})
    use_case = ProcessWhatsAppMessageUseCase(
        ask_use_case=MagicMock(),
        whatsapp_sender=mock_sender,
        transcriber=MagicMock(),
        vision_analyzer=MagicMock(),
    )

    added_entities = []
    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_entities.append(obj))
    mock_session.commit = AsyncMock()

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "from": "22997112233",
                        "type": "interactive",
                        "interactive": {
                            "button_reply": {"id": "autre_question", "title": "Autre question"}
                        },
                    }]
                }
            }]
        }]
    }

    res = await use_case.execute(session=mock_session, payload=payload)
    assert res["status"] == "prompted_new_question"
    assert len(added_entities) == 1
    assert isinstance(added_entities[0], CitizenInteraction)
    assert added_entities[0].legal_status == "conversation_reset"
    mock_session.commit.assert_awaited_once()
    mock_sender.send_text_message.assert_awaited_once()

