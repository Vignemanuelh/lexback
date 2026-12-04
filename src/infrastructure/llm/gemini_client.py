import asyncio
import logging
from typing import Any

from google.genai import types

from src.core.config import get_settings
from src.domain.schemas.intent import (
    DECISION_QUESTIONS,
    IntentDecision,
    strip_leading_politeness,
)
from src.domain.schemas.rag import (
    ConversationMessage,
    ConversationSubtype,
    InteractionKind,
    LegalResponseSchema,
)
from src.infrastructure.llm.retry import (
    build_genai_client,
    run_gemini_with_fallback,
    run_gemini_with_retry,
)

logger = logging.getLogger(__name__)
settings = get_settings()

_REWRITE_SYSTEM_INSTRUCTION = """Tu es un module de reformulation de requêtes juridiques sur le Code du numérique du Bénin.
Étant donné l'historique récent d'une conversation et le nouveau message du citoyen, réécris UNIQUEMENT ce nouveau message en une question autonome, claire et explicite en français pour la recherche documentaire.

RÈGLES STRICTES :
1. Si le nouveau message s'appuie sur le contexte précédent (« ça », « ce cas », « cette situation », « et si… », « quelle peine », « cet article », « dans ce cas », « explique mieux »), intègre le sujet concret précédent et les numéros d'articles précédemment cités s'ils éclairent la recherche.
2. Si le nouveau message porte déjà sur un sujet juridique totalement nouveau et autonome, conserve-le tel quel sans le modifier inutilement.
3. N'invente AUCUN fait ni AUCUN article absent de l'historique, et ne réponds pas à la question.
4. Réponds uniquement par la question reformulée en une seule phrase concise, sans guillemets ni préambule."""

_FOLLOWUP_MARKERS = (
    "et si",
    "et pour",
    "et dans",
    "et sur",
    "et avec",
    "et sans",
    "quelle peine",
    "quelle sanction",
    "quels risques",
    "quel risque",
    "pourquoi",
    "comment faire",
    "comment m",
    "explique",
    "précise",
    "cet article",
    "ce cas",
    "cette situation",
    "ça",
    "cela",
)


def fallback_contextualize_query(
    question: str,
    history: list[ConversationMessage],
) -> str:
    """Enrichit de façon déterministe une question de suivi sans appel LLM externe."""
    cleaned = question.strip()
    if not history:
        return cleaned

    lowered = cleaned.lower()
    is_short_or_referential = len(cleaned.split()) <= 10 or any(
        marker in lowered for marker in _FOLLOWUP_MARKERS
    )
    if not is_short_or_referential:
        return cleaned

    last_user_topic = next(
        (m.content.strip() for m in reversed(history) if m.role == "user" and m.content.strip()),
        "",
    )
    recent_articles: list[str] = []
    for m in reversed(history):
        if m.role == "assistant" and m.articles_cites:
            recent_articles = list(dict.fromkeys(m.articles_cites))[:3]
            break

    if not last_user_topic and not recent_articles:
        return cleaned

    context_parts: list[str] = []
    if last_user_topic:
        context_parts.append(last_user_topic[:200])
    if recent_articles:
        context_parts.append(", ".join(recent_articles))
    return f"{cleaned} (Contexte : {' — '.join(context_parts)})"


class GeminiClient:
    """Client d'intégration officiel Google GenAI pour Gemini, décisions et embeddings."""

    last_used_model: str | None = None

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.last_used_model = None
        self.client = build_genai_client(
            self.api_key,
            timeout_ms=settings.GEMINI_TIMEOUT_MS,
        )
        # L'API Decisions (gemini-decision-1) est exposée sur v1beta
        self.decision_client = build_genai_client(
            self.api_key,
            timeout_ms=settings.GEMINI_DECISION_TIMEOUT_MS,
            api_version="v1beta",
        )
        if not self.client:
            logger.warning(
                "GEMINI_API_KEY non configurée. Le client Gemini fonctionnera en mode simulation."
            )

    async def classify_intent(
        self,
        text: str,
        history_context: str | None = None,
    ) -> IntentDecision:
        """Qualifie l'intention citoyenne via gemini-decision-1 (sans génération de texte)."""
        cleaned = strip_leading_politeness(text)
        decision_client = self.decision_client
        if not decision_client:
            return IntentDecision(
                kind=InteractionKind.LEGAL_ANALYSIS,
                confidence=1.0,
                cleaned_query=cleaned,
                source="simulation",
            )

        decision_input = (
            f"Contexte récent de la conversation :\n{history_context}\n\n"
            f"Nouveau message du citoyen :\n{text}"
            if history_context and history_context.strip()
            else text
        )

        try:
            decisions_api: Any = getattr(decision_client, "decisions", None)
            if not decisions_api:
                return IntentDecision(
                    kind=InteractionKind.LEGAL_ANALYSIS,
                    confidence=1.0,
                    cleaned_query=cleaned,
                    source="fallback",
                )
            result = await asyncio.to_thread(
                lambda: decisions_api.create(
                    model=settings.GEMINI_DECISION_MODEL,
                    input=decision_input,
                    questions=DECISION_QUESTIONS,
                )
            )
            answers = getattr(result, "answers", None) or {}
            intent_ans = answers.get("intent")
            conv_ans = answers.get("conversation_type")

            raw_kind = str(getattr(intent_ans, "choice", ""))
            confidence = float(getattr(intent_ans, "confidence", 0.0))

            try:
                resolved_kind = InteractionKind(raw_kind)
            except ValueError:
                resolved_kind = InteractionKind.LEGAL_ANALYSIS

            # Fail-safe : en cas de doute du modèle décisionnel, laisser passer vers le RAG juridique
            if (
                resolved_kind != InteractionKind.LEGAL_ANALYSIS
                and confidence < settings.GEMINI_DECISION_MIN_CONFIDENCE
            ):
                return IntentDecision(
                    kind=InteractionKind.LEGAL_ANALYSIS,
                    confidence=confidence,
                    cleaned_query=cleaned,
                    source=f"{settings.GEMINI_DECISION_MODEL}-low-conf",
                )

            raw_subtype = str(getattr(conv_ans, "choice", ConversationSubtype.GREETING.value))
            try:
                resolved_subtype = ConversationSubtype(raw_subtype)
            except ValueError:
                resolved_subtype = ConversationSubtype.GREETING

            return IntentDecision(
                kind=resolved_kind,
                confidence=confidence,
                subtype=resolved_subtype,
                cleaned_query=cleaned if resolved_kind == InteractionKind.LEGAL_ANALYSIS else text.strip(),
                source=settings.GEMINI_DECISION_MODEL,
            )
        except Exception as exc:
            logger.warning("Repli après indisponibilité du modèle décisionnel: %s", exc)
            return IntentDecision(
                kind=InteractionKind.LEGAL_ANALYSIS,
                confidence=1.0,
                cleaned_query=cleaned,
                source="fallback",
            )

    async def contextualize_query(
        self,
        question: str,
        history: list[ConversationMessage],
    ) -> str:
        """Reformule une question de suivi en requête autonome pour le moteur hybride RAG."""
        cleaned = question.strip()
        if not history:
            return cleaned

        genai_client = self.client
        if not genai_client:
            return fallback_contextualize_query(cleaned, history)

        history_lines: list[str] = []
        for msg in history[-8:]:
            speaker = "Citoyen" if msg.role == "user" else "LexBénin"
            art_tag = (
                f" [Articles : {', '.join(msg.articles_cites)}]"
                if msg.role == "assistant" and msg.articles_cites
                else ""
            )
            history_lines.append(f"- {speaker}{art_tag} : {msg.content[:500]}")

        rewrite_prompt = (
            "HISTORIQUE RÉCENT :\n"
            + "\n".join(history_lines)
            + f"\n\nNOUVEAU MESSAGE DU CITOYEN :\n{cleaned}\n\nQUESTION REFORMULÉE :"
        )

        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=160,
            system_instruction=_REWRITE_SYSTEM_INSTRUCTION,
        )

        try:
            response, _used_model = await run_gemini_with_fallback(
                lambda model_name: genai_client.models.generate_content(
                    model=model_name,
                    contents=rewrite_prompt,
                    config=config,
                ),
                models=settings.get_text_model_candidates(),
                cooldown_seconds=settings.GEMINI_MODEL_COOLDOWN_SECONDS,
            )
            rewritten = (response.text or "").strip().strip('"\'«»` ')
            if 4 <= len(rewritten) <= 500:
                return rewritten
        except Exception as exc:
            logger.warning("Repli reformulation contextuelle après erreur LLM : %s", exc)

        return fallback_contextualize_query(cleaned, history)

    async def get_embedding(self, text: str) -> list[float]:
        """Génère l'embedding vectoriel dense pour un fragment de texte."""
        genai_client = self.client
        if not genai_client:
            # Mode fallback / test (vecteur unitaire dimension 768)
            return [0.0] * settings.EMBEDDING_DIMENSION

        try:
            response = await run_gemini_with_retry(
                lambda: genai_client.models.embed_content(
                    model=settings.GEMINI_EMBEDDING_MODEL,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=settings.EMBEDDING_DIMENSION,
                    ),
                )
            )
            # Récupère les valeurs du premier embedding
            if hasattr(response, "embeddings") and response.embeddings:
                vals = response.embeddings[0].values
                if vals is not None:
                    return list(vals)
            elif hasattr(response, "embedding") and response.embedding:
                vals = response.embedding.values
                if vals is not None:
                    return list(vals)
            return [0.0] * settings.EMBEDDING_DIMENSION
        except Exception as e:
            logger.error(f"Erreur lors de la génération de l'embedding Gemini: {e}")
            raise

    async def generate_legal_response(
        self, prompt: str, system_instruction: str
    ) -> LegalResponseSchema:
        """Génère une réponse juridique structurée avec bascule multi-modèles sur quota/saturation."""
        genai_client = self.client
        if not genai_client:
            raise RuntimeError("GEMINI_API_KEY requise pour la génération de réponses.")

        config = types.GenerateContentConfig(
            temperature=0.1,  # Température minimale pour un déterminisme maximal
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=LegalResponseSchema,
        )

        response, used_model = await run_gemini_with_fallback(
            lambda model_name: genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            ),
            models=settings.get_text_model_candidates(),
            cooldown_seconds=settings.GEMINI_MODEL_COOLDOWN_SECONDS,
        )
        self.last_used_model = used_model

        # Parse et valide via Pydantic
        content_text = response.text or "{}"
        return LegalResponseSchema.model_validate_json(content_text)
