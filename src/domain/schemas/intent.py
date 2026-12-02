import re
from dataclasses import dataclass
from typing import Any

from src.domain.schemas.rag import ConversationSubtype, InteractionKind

# Questions évaluées en un seul appel par google/gemini-decision-1 (zéro token généré)
DECISION_QUESTIONS: dict[str, dict[str, Any]] = {
    "intent": {
        "type": "choice",
        "instructions": (
            "Classe le message adressé à LexBénin (assistant juridique sur le Code du numérique du Bénin) "
            "selon l'intention dominante réelle, même s'il commence par une formule de politesse :"
        ),
        "criteria": {
            InteractionKind.CONVERSATIONAL.value: (
                "Salutation pure, remerciement, prise de nouvelles, au revoir, acquiescement simple "
                "(ex: Bonjour, Merci, Ok, Ça va) ou question sur l'identité/fonctionnement de LexBénin "
                "sans question juridique concrète."
            ),
            InteractionKind.CLARIFICATION_NEEDED.value: (
                "Message trop vague, incomplet ou bruit sans faits ni sujet juridique ou technique précis "
                "(ex: 'J ai un problème', 'test', 'aide moi')."
            ),
            InteractionKind.OUT_OF_SCOPE.value: (
                "Demande claire mais manifestement étrangère au droit, au numérique, aux données personnelles, "
                "aux réseaux sociaux ou aux infractions en ligne (ex: cuisine, météo, sport, mathématiques)."
            ),
            InteractionKind.LEGAL_ANALYSIS.value: (
                "Question ou situation impliquant une règle juridique, un acte en ligne, une photo, un appel, "
                "des réseaux sociaux, des données personnelles, une arnaque, la cybersécurité ou le Code du "
                "numérique (même précédée d'un 'Bonjour' ou d'une formule de politesse)."
            ),
        },
    },
    "conversation_type": {
        "type": "choice",
        "instructions": (
            "Si le message est conversationnel ou de politesse, choisis la nuance la plus adaptée :"
        ),
        "criteria": {
            ConversationSubtype.GREETING.value: (
                "Salutation ou prise de contact (bonjour, salut, bonsoir, comment ça va)."
            ),
            ConversationSubtype.THANKS.value: (
                "Remerciement ou satisfaction (merci, super merci, c'est gentil)."
            ),
            ConversationSubtype.GOODBYE.value: (
                "Prise de congé (au revoir, à bientôt, bonne journée de fin)."
            ),
            ConversationSubtype.ASSISTANT_INFO.value: (
                "Demande sur qui est LexBénin, son rôle ou comment l'utiliser."
            ),
            ConversationSubtype.ACKNOWLEDGEMENT.value: (
                "Acquiescement ou réponse brève neutre (ok, d'accord, oui, non)."
            ),
        },
    },
}

_LEADING_GREETING_PREFIX = re.compile(
    r"^\s*(?:bonjour+|bonsoir+|salut+|coucou+|hello+|hi+|hey+|bjr+|bsr+|slt+|salam+)"
    r"(?:\s+(?:lexb[eé]nin|l['’]assistant|assistant|monsieur|madame|ma[iî]tre|à\s+tous))?"
    r"\s*[,;:!.\-–]+\s*(.+)$",
    flags=re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class IntentDecision:
    """Résultat du routage d'intention avant interrogation documentaire RAG."""

    kind: InteractionKind
    confidence: float
    subtype: ConversationSubtype = ConversationSubtype.GREETING
    cleaned_query: str = ""
    source: str = "heuristic"


def strip_leading_politeness(raw_text: str) -> str:
    """Retire une formule de politesse d'attaque si une vraie requête la suit."""
    stripped = raw_text.strip()
    match = _LEADING_GREETING_PREFIX.match(stripped)
    if match:
        remainder = match.group(1).strip()
        if len(remainder) >= 4:
            return remainder
    return stripped
