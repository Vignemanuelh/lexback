import pytest
from pydantic import ValidationError

from src.domain.schemas.rag import (
    InteractionKind,
    LegalQuestionRequest,
    LegalQuestionResponse,
    LegalResponseSchema,
    LegalStatus,
)


def test_legal_status_enum():
    """RG-JUR4 : Vérification stricte des 4 statuts légaux autorisés."""
    assert LegalStatus.AUTORISE.value == "autorisé"
    assert LegalStatus.INTERDIT.value == "interdit"
    assert LegalStatus.A_RISQUE.value == "à risque"
    assert LegalStatus.ZONE_GRISE.value == "zone grise"


def test_legal_response_schema_validation():
    """Vérifie la sérialisation et les valeurs par défaut de LegalResponseSchema."""
    schema = LegalResponseSchema(
        statut_legal=LegalStatus.A_RISQUE,
        articles_cites=["Article 550"],
        explication_vulgarisee="Cette publication comporte des risques de diffamation.",
        conseil_pratique="Vérifiez les faits auprès d'une source officielle.",
        necessite_escalade=False,
    )
    assert schema.statut_legal == LegalStatus.A_RISQUE
    assert "avocat" in schema.avertissement_legal  # RG-JUR6 Avertissement présent par défaut


def test_question_request_length_validation():
    """Vérifie l'acceptation des messages courts non vides ('ok') et le rejet des chaînes blanches."""
    req = LegalQuestionRequest(question="  ok  ")
    assert req.question == "ok"

    with pytest.raises(ValidationError):
        LegalQuestionRequest(question="   ")


def test_legal_question_response_requires_status_only_for_legal_analysis():
    """RG-JUR4 : Exige statut_legal pour une analyse juridique, mais autorise None en conversation."""
    conv = LegalQuestionResponse(
        interaction_id="conv-1",
        response_kind=InteractionKind.CONVERSATIONAL,
        statut_legal=None,
        explication_vulgarisee="Bonjour ! Comment puis-je vous aider ?",
    )
    assert conv.statut_legal is None

    with pytest.raises(ValidationError, match="statut_legal est obligatoire"):
        LegalQuestionResponse(
            interaction_id="legal-1",
            response_kind=InteractionKind.LEGAL_ANALYSIS,
            statut_legal=None,
            explication_vulgarisee="Réponse juridique sans statut.",
        )
