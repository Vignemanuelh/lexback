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

