import re
import unicodedata

from src.domain.schemas.intent import IntentDecision
from src.domain.schemas.rag import ConversationSubtype, InteractionKind

DEFAULT_LEGAL_SUGGESTIONS: list[str] = [
    "Puis-je publier la photo d'une personne sur WhatsApp sans son accord ?",
    "Est-il légal d'enregistrer une conversation téléphonique sans prévenir ?",
    "Quels sont mes droits sur mes données personnelles selon l'APDP ?",
]

_VOCATIVE_OPT = r"(?:\s+(?:lexbenin|assistant|l\s*assistant|monsieur|madame|la\s+team|l\s*equipe|bot))*"

_TRIVIAL_PATTERNS: tuple[tuple[re.Pattern[str], InteractionKind, ConversationSubtype], ...] = (
    (
        re.compile(
            rf"^(?:bonjour+|bonsoir+|salut+|coucou+|hello+|hi+|hey+|bjr+|bsr+|slt+|yo+|salam+|"
            rf"bon\s+matin|bon\s+apres\s*midi|bonne\s+journee|bonne\s+soiree|"
            rf"ca\s+va(?:\s+bien)?|comment\s+(?:ca\s+va|vas\s*tu|allez\s*vous))({_VOCATIVE_OPT})$"
        ),
        InteractionKind.CONVERSATIONAL,
        ConversationSubtype.GREETING,
    ),
    (
        re.compile(
            rf"^(?:merci(?:\s+(?:beaucoup|bien|infiniment|d\s*avance))?|grand\s+merci|"
            rf"c\s*est\s+gentil|thanks|thank\s+you)({_VOCATIVE_OPT})$"
        ),
        InteractionKind.CONVERSATIONAL,
        ConversationSubtype.THANKS,
    ),
    (
        re.compile(
            rf"^(?:au\s+revoir|a\s+bientot|a\s+plus|a\+|bye+|ciao|bonne\s+continuation)({_VOCATIVE_OPT})$"
        ),
        InteractionKind.CONVERSATIONAL,
        ConversationSubtype.GOODBYE,
    ),
    (
        re.compile(
            r"^(?:aide|help|menu|qui\s+es\s*tu|tu\s+es\s+qui|c\s*est\s+quoi\s+lexbenin|"
            r"que\s+fais\s*tu|comment\s+(?:ca\s+marche|tu\s+fonctionnes))$"
        ),
        InteractionKind.CONVERSATIONAL,
        ConversationSubtype.ASSISTANT_INFO,
    ),
    (
        re.compile(r"^(?:ok+|okay|d\s*accord|dac+|entendu|super+|parfait+|genial|cool|compris|oui|non)$"),
        InteractionKind.CONVERSATIONAL,
        ConversationSubtype.ACKNOWLEDGEMENT,
    ),
    (
        re.compile(r"^(?:test+|testing|aaa+|azerty|qwerty)$"),
        InteractionKind.CLARIFICATION_NEEDED,
        ConversationSubtype.ACKNOWLEDGEMENT,
    ),
)


def _normalize_for_precheck(raw_text: str) -> str:
    """Normalise accents, ponctuation et espaces pour le pré-filtre lexical rapide."""
    decomposed = unicodedata.normalize("NFKD", raw_text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    alnum_spaces = re.sub(r"[^\w\s+]", " ", without_accents)
    return re.sub(r"\s+", " ", alnum_spaces).strip()


def precheck_obvious_intent(raw_text: str) -> IntentDecision | None:
    """Détecte en < 1 ms les salutations, politesses ou bruits manifestes sans appel réseau."""
    trimmed = raw_text.strip()
    if not trimmed:
        return IntentDecision(
            kind=InteractionKind.CLARIFICATION_NEEDED,
            confidence=1.0,
            subtype=ConversationSubtype.ACKNOWLEDGEMENT,
            cleaned_query="",
            source="heuristic",
        )

    alpha_count = sum(1 for ch in trimmed if ch.isalpha())
    if alpha_count < 2:
        return IntentDecision(
            kind=InteractionKind.CLARIFICATION_NEEDED,
            confidence=1.0,
            subtype=ConversationSubtype.ACKNOWLEDGEMENT,
            cleaned_query=trimmed,
            source="heuristic",
        )

    normalized = _normalize_for_precheck(trimmed)
    for pattern, kind, subtype in _TRIVIAL_PATTERNS:
        if pattern.match(normalized):
            return IntentDecision(
                kind=kind,
                confidence=1.0,
                subtype=subtype,
                cleaned_query=trimmed,
                source="heuristic",
            )
    return None


def build_non_legal_reply(decision: IntentDecision) -> tuple[str, list[str]]:
    """Construit la réponse adaptée aux messages non juridiques sans verdict ni escalade."""
    if decision.kind == InteractionKind.CONVERSATIONAL:
        replies: dict[ConversationSubtype, tuple[str, list[str]]] = {
            ConversationSubtype.GREETING: (
                "Bonjour ! Je suis LexBénin, votre assistant d'information citoyenne sur le Code du "
                "numérique du Bénin. Décrivez-moi votre situation en langage simple (texte, note vocale "
                "ou capture d'écran) et je vous indiquerai les règles applicables.",
                list(DEFAULT_LEGAL_SUGGESTIONS),
            ),
            ConversationSubtype.THANKS: (
                "Avec plaisir ! N'hésitez pas si vous avez une autre question sur vos droits et "
                "obligations numériques au Bénin.",
                [],
            ),
            ConversationSubtype.GOODBYE: (
                "Au revoir et à bientôt sur LexBénin !",
                [],
            ),
            ConversationSubtype.ASSISTANT_INFO: (
                "Je suis LexBénin, un service civique gratuit d'information sur le Code du numérique "
                "béninois (Loi N° 2017-20 modifiée). Vous pouvez me décrire une action ou un message "
                "reçu par écrit, note vocale ou capture d'écran — ou choisir une question ci-dessous.",
                list(DEFAULT_LEGAL_SUGGESTIONS),
            ),
            ConversationSubtype.ACKNOWLEDGEMENT: (
                "Je reste à votre écoute ! Posez-moi votre question sur le Code du numérique ou "
                "choisissez l'un des exemples ci-dessous.",
                list(DEFAULT_LEGAL_SUGGESTIONS),
            ),
        }
        return replies[decision.subtype]

    if decision.kind == InteractionKind.CLARIFICATION_NEEDED:
        return (
            "Pour vous apporter une réponse fiable fondée sur le Code du numérique, pourriez-vous "
            "préciser votre situation ? Par exemple : s'agit-il d'une photo partagée sans accord, "
            "d'un enregistrement d'appel, d'une publication en ligne ou de vos données personnelles ?",
            list(DEFAULT_LEGAL_SUGGESTIONS),
        )

    # InteractionKind.OUT_OF_SCOPE
    return (
        "Je suis spécialisé uniquement dans le Code du numérique du Bénin (publications en ligne, "
        "vie privée, protection des données APDP, cyberharcèlement, commerce électronique et "
        "sécurité numérique). Pour ce domaine, décrivez votre question ou essayez un exemple ci-dessous.",
        list(DEFAULT_LEGAL_SUGGESTIONS),
    )
