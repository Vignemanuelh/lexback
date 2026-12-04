from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.use_cases.ask_legal_question import AskLegalQuestionUseCase
from src.domain.schemas.rag import LegalQuestionRequest, LegalStatus


@pytest.mark.asyncio
async def test_ask_use_case_empty_search_escalates():
    """RG-JUR1 & RG-JUR5 : Si aucun article n'est trouvé, escalade immédiate sans appel LLM."""
    mock_gemini = MagicMock()
    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[])  # Aucun article trouvé
    mock_guardrail = MagicMock()

    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    request = LegalQuestionRequest(
        question="Quelle est la règle sur le vol de drone non connecté ?"
    )
    response = await use_case.execute(session=mock_session, request=request)

    assert response.statut_legal == LegalStatus.ZONE_GRISE
    assert response.necessite_escalade is True
    # Vérifie que Gemini n'a pas été appelé inutilement
    mock_gemini.generate_legal_response.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_success_with_guardrail():
    """Vérifie le flux nominal complet avec recherche, appel LLM et garde-fou."""
    from src.application.guardrails.citation_guardrail import GuardrailResult
    from src.domain.entities.law import LegalArticle, LegalStructure
    from src.domain.schemas.rag import LegalResponseSchema
    from src.infrastructure.search.hybrid_search import SearchResult

    art = LegalArticle(
        article_number="552",
        full_content="La captation de l'image d'une personne sans son accord est punie.",
        is_in_force=True,
    )
    struct = LegalStructure(
        structure_type="CHAPITRE",
        number_label="II",
        title="Atteintes à la vie privée",
    )
    search_hit = SearchResult(
        article=art,
        structure=struct,
        rrf_score=0.85,
        dense_rank=1,
        fts_rank=1,
    )

    mock_gemini = MagicMock()
    llm_resp = LegalResponseSchema(
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 552"],
        explication_vulgarisee="C'est interdit par l'article 552.",
        conseil_pratique="Ne diffusez pas la photo.",
        necessite_escalade=False,
    )
    mock_gemini.generate_legal_response = AsyncMock(return_value=llm_resp)

    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[search_hit])

    mock_guardrail = MagicMock()
    mock_guardrail.validate.return_value = GuardrailResult(
        is_valid=True,
        validated_response=llm_resp,
        hallucinated_articles=[],
    )

    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    request = LegalQuestionRequest(
        question="Puis-je diffuser une photo d'un collègue sans lui demander ?"
    )
    response = await use_case.execute(session=mock_session, request=request)

    assert response.statut_legal == LegalStatus.INTERDIT
    assert response.necessite_escalade is False
    assert len(response.sources) == 1
    assert response.sources[0].article_number == "Article 552"
    assert response.confidence_score == 1.0
    mock_gemini.generate_legal_response.assert_called_once()


@pytest.mark.asyncio
async def test_ask_use_case_greeting_short_circuits_rag_and_escalation():
    """Un simple 'Bonjour' répond poliment sans RAG, sans badge Zone grise ni escalade."""
    from src.domain.schemas.rag import InteractionKind

    mock_gemini = MagicMock()
    mock_gemini.classify_intent = AsyncMock()
    mock_search = MagicMock()
    mock_search.search = AsyncMock()
    mock_guardrail = MagicMock()

    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    res = await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(question="Bonjour"),
    )

    assert res.response_kind == InteractionKind.CONVERSATIONAL
    assert res.statut_legal is None
    assert res.articles_cites == []
    assert res.sources == []
    assert res.necessite_escalade is False
    assert res.avertissement_legal == ""
    assert len(res.suggestions) == 3
    mock_search.search.assert_not_called()
    mock_gemini.generate_legal_response.assert_not_called()
    mock_gemini.classify_intent.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_decision_model_out_of_scope_and_prefix_stripping():
    """Vérifie le routage out_of_scope via gemini-decision-1 et le décapage sur vraie question."""
    from src.application.guardrails.citation_guardrail import GuardrailResult
    from src.domain.entities.law import LegalArticle
    from src.domain.schemas.intent import IntentDecision
    from src.domain.schemas.rag import InteractionKind, LegalResponseSchema
    from src.infrastructure.search.hybrid_search import SearchResult

    # 1. Question hors-sujet classée par gemini-decision-1
    mock_gemini = MagicMock()
    mock_gemini.classify_intent = AsyncMock(
        return_value=IntentDecision(
            kind=InteractionKind.OUT_OF_SCOPE,
            confidence=0.999,
            source="gemini-decision-1",
        )
    )
    mock_search = MagicMock()
    mock_search.search = AsyncMock()
    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=MagicMock(),
    )

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    oos_res = await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(question="Quelle est la recette du riz au gras ?"),
    )
    assert oos_res.response_kind == InteractionKind.OUT_OF_SCOPE
    assert oos_res.statut_legal is None
    assert oos_res.necessite_escalade is False
    mock_search.search.assert_not_called()

    # 2. Vraie question précédée de "Bonjour," -> décapage pour search sans perdre l'analyse
    art = LegalArticle(article_number="574", full_content="Vie privée.", is_in_force=True)
    mock_search.search = AsyncMock(
        return_value=[SearchResult(article=art, structure=None, rrf_score=0.9)]
    )
    llm_resp = LegalResponseSchema(
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 574"],
        explication_vulgarisee="Interdit par l'article 574.",
        conseil_pratique="Demandez l'accord écrit.",
        necessite_escalade=False,
    )
    mock_gemini.classify_intent = AsyncMock(
        return_value=IntentDecision(
            kind=InteractionKind.LEGAL_ANALYSIS,
            confidence=0.99,
            cleaned_query="puis-je publier la photo d'un inconnu ?",
            source="gemini-decision-1",
        )
    )
    mock_gemini.generate_legal_response = AsyncMock(return_value=llm_resp)
    mock_guardrail = MagicMock()
    mock_guardrail.validate.return_value = GuardrailResult(
        is_valid=True,
        validated_response=llm_resp,
        hallucinated_articles=[],
    )
    use_case_legal = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )

    legal_res = await use_case_legal.execute(
        session=mock_session,
        request=LegalQuestionRequest(question="Bonjour, puis-je publier la photo d'un inconnu ?"),
    )
    assert legal_res.response_kind == InteractionKind.LEGAL_ANALYSIS
    assert legal_res.statut_legal == LegalStatus.INTERDIT
    mock_search.search.assert_awaited_once()
    assert mock_search.search.call_args.kwargs["query"] == "puis-je publier la photo d'un inconnu ?"


@pytest.mark.asyncio
async def test_ask_use_case_loads_db_history_and_contextualizes_followup():
    """Vérifie que les tours précédents en base contextualisent la recherche et le prompt Gemini."""
    from datetime import timedelta

    from src.application.guardrails.citation_guardrail import GuardrailResult
    from src.core.security import utcnow_naive
    from src.domain.entities.interaction import CitizenInteraction
    from src.domain.entities.law import LegalArticle
    from src.domain.schemas.intent import IntentDecision
    from src.domain.schemas.rag import InteractionKind, LegalResponseSchema
    from src.infrastructure.search.hybrid_search import SearchResult

    past_turn = CitizenInteraction(
        channel="WEB",
        user_hash="hashed-sess",
        raw_input="Puis-je publier la photo d'un collègue sur WhatsApp sans accord ?",
        input_type="TEXT",
        normalized_query="publier photo collègue WhatsApp sans accord",
        legal_status="interdit",
        response_text="Non, la diffusion sans consentement préalable est interdite.",
        cited_articles=["Article 552"],
        confidence_score=1.0,
        is_escalated=False,
        created_at=utcnow_naive() - timedelta(minutes=3),
    )

    mock_scalars = MagicMock()
    mock_scalars.all.return_value = [past_turn]
    mock_exec_res = MagicMock()
    mock_exec_res.scalars.return_value = mock_scalars

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_exec_res)
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    art = LegalArticle(article_number="552", full_content="Vie privée.", is_in_force=True)
    mock_search = MagicMock()
    mock_search.search = AsyncMock(
        return_value=[SearchResult(article=art, structure=None, rrf_score=0.9)]
    )

    llm_resp = LegalResponseSchema(
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 552"],
        explication_vulgarisee="Même supprimée après coup, la publication sans accord reste répréhensible.",
        conseil_pratique="Ne diffusez pas l'image.",
        necessite_escalade=False,
    )
    mock_gemini = MagicMock()
    mock_gemini.classify_intent = AsyncMock(
        return_value=IntentDecision(
            kind=InteractionKind.LEGAL_ANALYSIS,
            confidence=0.98,
            cleaned_query="Et si je la supprime 5 minutes après ?",
            source="gemini-decision-1",
        )
    )
    mock_gemini.contextualize_query = AsyncMock(
        return_value="Légalité de la suppression après 5 minutes d'une photo publiée sur WhatsApp sans accord (Article 552)"
    )
    mock_gemini.generate_legal_response = AsyncMock(return_value=llm_resp)

    mock_guardrail = MagicMock()
    mock_guardrail.validate.return_value = GuardrailResult(
        is_valid=True,
        validated_response=llm_resp,
        hallucinated_articles=[],
    )

    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini,
        search_engine=mock_search,
        guardrail=mock_guardrail,
    )

    res = await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(
            question="Et si je la supprime 5 minutes après ?",
            user_id="session-uuid-123456",
            channel="WEB",
        ),
    )

    assert res.statut_legal == LegalStatus.INTERDIT
    # Le classifieur a reçu le contexte de conversation
    assert "history_context" in mock_gemini.classify_intent.call_args.kwargs
    assert "collègue" in mock_gemini.classify_intent.call_args.kwargs["history_context"]
    # La recherche hybride utilise la requête reformulée autonome
    assert (
        mock_search.search.call_args.kwargs["query"]
        == "Légalité de la suppression après 5 minutes d'une photo publiée sur WhatsApp sans accord (Article 552)"
    )
    # Le prompt Gemini final contient l'historique et le nouveau message
    prompt_arg = mock_gemini.generate_legal_response.call_args.kwargs["prompt"]
    assert "HISTORIQUE RÉCENT DE LA CONVERSATION" in prompt_arg
    assert "Article 552" in prompt_arg
    assert "Et si je la supprime 5 minutes après ?" in prompt_arg


@pytest.mark.asyncio
async def test_ask_use_case_isolates_generic_user_ids_and_respects_reset_marker():
    """Vérifie qu'un identifiant générique n'expose pas la DB et qu'un marqueur reset coupe le fil."""
    from datetime import timedelta

    from src.application.guardrails.citation_guardrail import GuardrailResult
    from src.core.security import utcnow_naive
    from src.domain.entities.interaction import CitizenInteraction
    from src.domain.entities.law import LegalArticle
    from src.domain.schemas.rag import ConversationMessage, LegalResponseSchema
    from src.infrastructure.search.hybrid_search import SearchResult

    old_turn = CitizenInteraction(
        channel="WHATSAPP",
        user_hash="wa-hash",
        raw_input="Ancien sujet sur le e-commerce",
        input_type="TEXT",
        normalized_query="e-commerce",
        legal_status="autorisé",
        response_text="Ancienne réponse.",
        cited_articles=["Article 100"],
        confidence_score=1.0,
        is_escalated=False,
        created_at=utcnow_naive() - timedelta(minutes=10),
    )
    reset_marker = CitizenInteraction(
        channel="WHATSAPP",
        user_hash="wa-hash",
        raw_input="[NOUVELLE_CONVERSATION]",
        input_type="SYSTEM",
        normalized_query="",
        legal_status="conversation_reset",
        response_text="",
        cited_articles=[],
        confidence_score=1.0,
        is_escalated=False,
        created_at=utcnow_naive() - timedelta(minutes=2),
    )

    mock_scalars = MagicMock()
    mock_scalars.all.return_value = [reset_marker, old_turn]
    mock_exec_res = MagicMock()
    mock_exec_res.scalars.return_value = mock_scalars

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_exec_res)
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    art = LegalArticle(article_number="552", full_content="Image.", is_in_force=True)
    mock_search = MagicMock()
    mock_search.search = AsyncMock(
        return_value=[SearchResult(article=art, structure=None, rrf_score=0.9)]
    )
    llm_resp = LegalResponseSchema(
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 552"],
        explication_vulgarisee="Réponse isolée.",
        conseil_pratique="RAS.",
        necessite_escalade=False,
    )
    mock_gemini = MagicMock()
    mock_gemini.contextualize_query = AsyncMock()
    mock_gemini.generate_legal_response = AsyncMock(return_value=llm_resp)
    mock_guardrail = MagicMock()
    mock_guardrail.validate.return_value = GuardrailResult(
        is_valid=True, validated_response=llm_resp, hallucinated_articles=[]
    )
    use_case = AskLegalQuestionUseCase(
        gemini_client=mock_gemini, search_engine=mock_search, guardrail=mock_guardrail
    )

    # 1. WhatsApp avec prehashed_user_hash mais marqueur reset -> historique coupé !
    await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(question="Bonjour, quelle règle pour les photos ?", channel="WHATSAPP"),
        prehashed_user_hash="wa-hash",
    )
    mock_gemini.contextualize_query.assert_not_called()
    assert "HISTORIQUE RÉCENT" not in mock_gemini.generate_legal_response.call_args.kwargs["prompt"]

    # 2. Identifiant générique "web_citizen" sans history -> ne doit JAMAIS requêter la DB
    mock_session.execute.reset_mock()
    await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(question="Question anonyme", user_id="web_citizen", channel="WEB"),
    )
    mock_session.execute.assert_not_called()

    # 3. Repli client history explicite quand DB vide ou non isolée
    mock_gemini.contextualize_query = AsyncMock(
        return_value="Quelle sanction pour une photo diffusée sur WhatsApp ?"
    )
    await use_case.execute(
        session=mock_session,
        request=LegalQuestionRequest(
            question="Quelle sanction ?",
            user_id="web_citizen",
            channel="WEB",
            history=[ConversationMessage(role="user", content="Photo WhatsApp sans accord")],
        ),
    )
    mock_gemini.contextualize_query.assert_awaited_once()
    assert "HISTORIQUE RÉCENT" in mock_gemini.generate_legal_response.call_args.kwargs["prompt"]

