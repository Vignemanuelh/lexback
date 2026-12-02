import pytest

from src.application.guardrails.intent_classifier import (
    DEFAULT_LEGAL_SUGGESTIONS,
    build_non_legal_reply,
    precheck_obvious_intent,
)
from src.domain.schemas.intent import IntentDecision, strip_leading_politeness
from src.domain.schemas.rag import ConversationSubtype, InteractionKind


@pytest.mark.parametrize(
    ("text", "expected_kind", "expected_subtype"),
    [
        ("Bonjour", InteractionKind.CONVERSATIONAL, ConversationSubtype.GREETING),
        ("Bonsoir LexBénin !", InteractionKind.CONVERSATIONAL, ConversationSubtype.GREETING),
        ("Salut 👋", InteractionKind.CONVERSATIONAL, ConversationSubtype.GREETING),
        ("Ça va ?", InteractionKind.CONVERSATIONAL, ConversationSubtype.GREETING),
        ("Merci beaucoup !", InteractionKind.CONVERSATIONAL, ConversationSubtype.THANKS),
        ("Au revoir", InteractionKind.CONVERSATIONAL, ConversationSubtype.GOODBYE),
        ("Qui es-tu ?", InteractionKind.CONVERSATIONAL, ConversationSubtype.ASSISTANT_INFO),
        ("aide", InteractionKind.CONVERSATIONAL, ConversationSubtype.ASSISTANT_INFO),
        ("Ok", InteractionKind.CONVERSATIONAL, ConversationSubtype.ACKNOWLEDGEMENT),
        ("test", InteractionKind.CLARIFICATION_NEEDED, ConversationSubtype.ACKNOWLEDGEMENT),
        ("???", InteractionKind.CLARIFICATION_NEEDED, ConversationSubtype.ACKNOWLEDGEMENT),
        ("   ", InteractionKind.CLARIFICATION_NEEDED, ConversationSubtype.ACKNOWLEDGEMENT),
    ],
)
def test_precheck_obvious_intent_trivial_messages(text, expected_kind, expected_subtype):
    """Vérifie le court-circuit instantané des salutations, politesses et bruits évidents."""
    decision = precheck_obvious_intent(text)
    assert decision is not None
    assert decision.kind == expected_kind
    assert decision.subtype == expected_subtype
    assert decision.source == "heuristic"


@pytest.mark.parametrize(
    "text",
    [
        "Bonjour, puis-je publier la photo d'un inconnu sur WhatsApp sans son consentement ?",
        "Bonsoir maître, est-il légal d'enregistrer un appel téléphonique ?",
        "Merci de me préciser ce que prévoit la loi sur le cyberharcèlement.",
        "Quelle est la recette du riz au gras ?",
        "Quelle est la règle sur le vol de drone non connecté ?",
    ],
)
def test_precheck_does_not_swallow_questions_or_subtle_inputs(text):
    """Vérifie que les vraies questions (même avec Bonjour) passent à gemini-decision-1 / RAG."""
    assert precheck_obvious_intent(text) is None


def test_strip_leading_politeness():
    """Vérifie le nettoyage de la formule de politesse sans tronquer la vraie question."""
    cleaned = strip_leading_politeness(
        "Bonjour LexBénin, est-il légal d'enregistrer un appel privé ?"
    )
    assert cleaned == "est-il légal d'enregistrer un appel privé ?"
    assert strip_leading_politeness("Bonjour") == "Bonjour"


def test_build_non_legal_reply_outputs():
    """Vérifie le contenu et les suggestions des réponses non juridiques."""
    greeting_msg, suggestions = build_non_legal_reply(
        IntentDecision(
            kind=InteractionKind.CONVERSATIONAL,
            confidence=0.99,
            subtype=ConversationSubtype.GREETING,
        )
    )
    assert "LexBénin" in greeting_msg
    assert suggestions == DEFAULT_LEGAL_SUGGESTIONS

    thanks_msg, thanks_suggestions = build_non_legal_reply(
        IntentDecision(
            kind=InteractionKind.CONVERSATIONAL,
            confidence=0.99,
            subtype=ConversationSubtype.THANKS,
        )
    )
    assert "Avec plaisir" in thanks_msg
    assert thanks_suggestions == []

    oos_msg, oos_suggestions = build_non_legal_reply(
        IntentDecision(kind=InteractionKind.OUT_OF_SCOPE, confidence=0.99)
    )
    assert "Code du numérique" in oos_msg
    assert len(oos_suggestions) == 3

    clar_msg, clar_suggestions = build_non_legal_reply(
        IntentDecision(kind=InteractionKind.CLARIFICATION_NEEDED, confidence=0.99)
    )
    assert "préciser votre situation" in clar_msg
    assert len(clar_suggestions) == 3
