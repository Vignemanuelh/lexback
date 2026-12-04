from unittest.mock import MagicMock

import pytest

from src.domain.schemas.rag import LegalResponseSchema, LegalStatus
from src.infrastructure.llm.gemini_client import GeminiClient


@pytest.mark.asyncio
async def test_gemini_client_fallback_mode():
    """Vérifie le mode fallback / simulation quand aucune clé d'API n'est fournie."""
    client = GeminiClient(api_key=None)
    client.client = None

    vec = await client.get_embedding("Test question")
    assert len(vec) == 768
    assert all(v == 0.0 for v in vec)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY requise"):
        await client.generate_legal_response("prompt", "sys")


@pytest.mark.asyncio
async def test_gemini_client_embedding_mock():
    """Vérifie la génération d'embeddings avec un client mocké."""
    client = GeminiClient(api_key="fake-key")
    mock_genai_client = MagicMock()
    mock_resp = MagicMock()
    mock_item = MagicMock()
    mock_item.values = [0.1, 0.2, 0.3]
    mock_resp.embeddings = [mock_item]
    mock_genai_client.models.embed_content.return_value = mock_resp
    client.client = mock_genai_client

    vec = await client.get_embedding("Quels sont mes droits ?")
    assert vec == [0.1, 0.2, 0.3]
    call_kwargs = mock_genai_client.models.embed_content.call_args.kwargs
    assert call_kwargs["config"].output_dimensionality == 768


@pytest.mark.asyncio
async def test_gemini_client_generate_response_mock():
    """Vérifie la génération structurée avec un client mocké."""
    client = GeminiClient(api_key="fake-key")
    mock_genai_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = """{
        "statut_legal": "autorisé",
        "articles_cites": ["Article 100"],
        "explication_vulgarisee": "Cette action est permise.",
        "conseil_pratique": "Respectez les conditions générales.",
        "avertissement_legal": "Outil d'information.",
        "necessite_escalade": false
    }"""
    mock_genai_client.models.generate_content.return_value = mock_resp
    client.client = mock_genai_client

    res = await client.generate_legal_response("prompt", "sys")
    assert isinstance(res, LegalResponseSchema)
    assert res.statut_legal == LegalStatus.AUTORISE
    assert res.articles_cites == ["Article 100"]


@pytest.mark.asyncio
async def test_gemini_client_fallback_on_429_and_cooldown(monkeypatch):
    """Vérifie la bascule automatique sur quota 429 et la mise en cooldown du modèle saturé."""
    from src.core.config import Settings
    from src.infrastructure.llm import gemini_client as gc_module
    from src.infrastructure.llm.retry import clear_model_cooldowns

    clear_model_cooldowns()
    monkeypatch.setattr(gc_module, "settings", Settings(_env_file=None))
    client = GeminiClient(api_key="fake-key")
    mock_genai_client = MagicMock()
    ok_resp = MagicMock()
    ok_resp.text = """{
        "statut_legal": "autorisé",
        "articles_cites": ["Article 100"],
        "explication_vulgarisee": "Permis.",
        "conseil_pratique": "RAS.",
        "avertissement_legal": "Info.",
        "necessite_escalade": false
    }"""

    called_models: list[str] = []

    def fake_generate(*, model: str, **_kwargs):
        called_models.append(model)
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: free tier limit reached")
        return ok_resp

    mock_genai_client.models.generate_content.side_effect = fake_generate
    client.client = mock_genai_client

    res1 = await client.generate_legal_response("prompt", "sys")
    assert res1.statut_legal == LegalStatus.AUTORISE
    assert client.last_used_model == "gemini-3.1-flash-lite"
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    # Appel suivant pendant le cooldown : saute directement gemini-3.5-flash-lite
    called_models.clear()
    res2 = await client.generate_legal_response("prompt", "sys")
    assert res2.statut_legal == LegalStatus.AUTORISE
    assert called_models == ["gemini-3.1-flash-lite"]
    clear_model_cooldowns()


@pytest.mark.asyncio
async def test_gemini_client_does_not_swallow_non_fallback_errors():
    """Vérifie qu'une erreur client 400 (non liée au quota) échoue immédiatement."""
    from src.infrastructure.llm.retry import clear_model_cooldowns

    clear_model_cooldowns()
    client = GeminiClient(api_key="fake-key")
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.side_effect = ValueError("400 INVALID_ARGUMENT")
    client.client = mock_genai_client

    with pytest.raises(ValueError, match="400 INVALID_ARGUMENT"):
        await client.generate_legal_response("prompt", "sys")
    assert mock_genai_client.models.generate_content.call_count == 1


def test_build_genai_client_and_504_fallback(monkeypatch):
    """Vérifie la configuration attempts=1/timeout sur le client GenAI et la bascule sur 504."""
    from src.infrastructure.llm import retry as retry_module
    from src.infrastructure.llm.retry import build_genai_client, is_fallback_eligible_error

    assert build_genai_client(None) is None

    captured: dict = {}

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options

    monkeypatch.setattr(retry_module.genai, "Client", FakeClient)
    built = build_genai_client("test-key", timeout_ms=12345)
    assert isinstance(built, FakeClient)
    assert captured["api_key"] == "test-key"
    assert captured["http_options"].timeout == 12345
    assert captured["http_options"].retry_options.attempts == 1

    assert is_fallback_eligible_error(RuntimeError("504 DEADLINE_EXCEEDED: timed out")) is True


@pytest.mark.asyncio
async def test_gemini_client_classify_intent_decision_model(monkeypatch):
    """Vérifie le routage via gemini-decision-1, le seuil de confiance et le repli fail-safe."""
    from types import SimpleNamespace

    from src.core.config import Settings
    from src.domain.schemas.rag import ConversationSubtype, InteractionKind
    from src.infrastructure.llm import gemini_client as gc_module

    monkeypatch.setattr(gc_module, "settings", Settings(_env_file=None))

    # 1. Mode simulation (sans clé API) -> laisse passer vers legal_analysis
    sim_client = GeminiClient(api_key=None)
    sim_client.decision_client = None
    sim_dec = await sim_client.classify_intent("Quelle est la recette du riz ?")
    assert sim_dec.kind == InteractionKind.LEGAL_ANALYSIS
    assert sim_dec.source == "simulation"

    # 2. Réponse conversationnelle haute confiance
    client = GeminiClient(api_key="fake-key")
    mock_decision_client = MagicMock()
    mock_decision_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "intent": SimpleNamespace(choice="conversational", confidence=0.99),
            "conversation_type": SimpleNamespace(choice="greeting", confidence=0.98),
        }
    )
    client.decision_client = mock_decision_client
    dec = await client.classify_intent("Bonjour monsieur comment allez-vous aujourd'hui ?")
    assert dec.kind == InteractionKind.CONVERSATIONAL
    assert dec.subtype == ConversationSubtype.GREETING
    assert dec.confidence == 0.99
    assert dec.source == "gemini-decision-1"

    # 3. Confiance sous le seuil minimal (0.40 < 0.65) -> repli prudent sur legal_analysis
    mock_decision_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "intent": SimpleNamespace(choice="out_of_scope", confidence=0.40),
            "conversation_type": SimpleNamespace(choice="greeting", confidence=0.50),
        }
    )
    low_dec = await client.classify_intent("Drone connecté")
    assert low_dec.kind == InteractionKind.LEGAL_ANALYSIS
    assert low_dec.source.endswith("-low-conf")

    # 4. Erreur réseau/API Decisions -> repli sans exception vers legal_analysis
    mock_decision_client.decisions.create.side_effect = RuntimeError("503 UNAVAILABLE")
    err_dec = await client.classify_intent("Bonjour monsieur ?")
    assert err_dec.kind == InteractionKind.LEGAL_ANALYSIS
    assert err_dec.source == "fallback"


@pytest.mark.asyncio
async def test_gemini_client_contextualize_query_and_classify_with_history(monkeypatch):
    """Vérifie la contextualisation de requête (LLM & repli) et le passage d'historique au classifieur."""
    from types import SimpleNamespace

    from src.core.config import Settings
    from src.domain.schemas.rag import ConversationMessage
    from src.infrastructure.llm import gemini_client as gc_module
    from src.infrastructure.llm.retry import clear_model_cooldowns

    clear_model_cooldowns()
    monkeypatch.setattr(gc_module, "settings", Settings(_env_file=None))

    history = [
        ConversationMessage(
            role="user",
            content="Puis-je diffuser la photo d'un tiers sur WhatsApp ?",
        ),
        ConversationMessage(
            role="assistant",
            content="C'est interdit sans accord.",
            articles_cites=["Article 552"],
        ),
    ]

    # 1. Repli déterministe sans client GenAI configuré
    offline_client = GeminiClient(api_key=None)
    offline_client.client = None
    rewritten_offline = await offline_client.contextualize_query("Et quelle peine ?", history)
    assert "Et quelle peine ?" in rewritten_offline
    assert "Article 552" in rewritten_offline

    # 2. Reformulation Gemini avec historique + classify_intent avec history_context
    client = GeminiClient(api_key="fake-key")
    mock_genai_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "« Quelle sanction pénale s'applique à la diffusion d'une photo sans accord (Article 552) ? »"
    mock_genai_client.models.generate_content.return_value = mock_resp
    client.client = mock_genai_client

    rewritten = await client.contextualize_query("Et quelle peine ?", history)
    assert rewritten == "Quelle sanction pénale s'applique à la diffusion d'une photo sans accord (Article 552) ?"

    mock_decision_client = MagicMock()
    mock_decision_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "intent": SimpleNamespace(choice="legal_analysis", confidence=0.97),
            "conversation_type": SimpleNamespace(choice="acknowledgement", confidence=0.6),
        }
    )
    client.decision_client = mock_decision_client
    await client.classify_intent("Et quelle peine ?", history_context="Citoyen: Photo WhatsApp")
    decision_input = mock_decision_client.decisions.create.call_args.kwargs["input"]
    assert "Contexte récent" in decision_input
    assert "Et quelle peine ?" in decision_input
    clear_model_cooldowns()
