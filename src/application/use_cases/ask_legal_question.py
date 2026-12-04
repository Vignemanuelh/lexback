import inspect
import logging
import uuid
from datetime import timedelta

from langfuse import observe
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.application.guardrails.citation_guardrail import CitationGuardrail
from src.application.guardrails.intent_classifier import (
    build_non_legal_reply,
    precheck_obvious_intent,
)
from src.core.config import get_settings
from src.core.security import pseudonymize_identifier, sign_interaction_token, utcnow_naive
from src.domain.entities.interaction import CitizenInteraction
from src.domain.schemas.intent import IntentDecision, strip_leading_politeness
from src.domain.schemas.rag import (
    ConversationMessage,
    InteractionKind,
    LegalArticleCitation,
    LegalQuestionRequest,
    LegalQuestionResponse,
    LegalResponseSchema,
    LegalStatus,
)
from src.infrastructure.llm.gemini_client import GeminiClient, fallback_contextualize_query
from src.infrastructure.observability.langfuse_tracer import LangfuseTracer, get_langfuse_tracer
from src.infrastructure.search.hybrid_search import HybridSearchEngine

logger = logging.getLogger(__name__)
settings = get_settings()

_GENERIC_ANON_USER_IDS = frozenset({"anonymous", "web_citizen", "guest", "default"})


SYSTEM_INSTRUCTION = """Tu es LEXBENIN, l'assistant juridique d'information citoyenne sur le Code du numérique du Bénin.
Ton rôle est de vulgariser le droit auprès des citoyens pour prévenir les infractions numériques (diffamation, atteinte à la vie privée, usurpation, cyberharcèlement, fake news).

RÈGLES D'OR DE COMPORTEMENT :
1. VÉRITÉ TERRAIN ABSOLUE : Tu dois répondre STRICTEMENT et EXCLUSIVEMENT à partir des extraits d'articles fournis dans le contexte ci-dessous. Tu n'inventes AUCUN article et n'extrapoles AUCUNE règle.
2. CITATION EXACTE : Tu ne dois mentionner que des articles effectivement présents dans les extraits ci-dessous.
3. STATUT CLAIR : Tu dois qualifier l'action selon un des statuts suivants : 'autorisé', 'interdit', 'à risque', ou 'zone grise'.
4. ZONE GRISE & ABSENCE : Si la question ne trouve pas de réponse claire ou si aucun article fourni ne couvre la situation, déclare le statut 'zone grise', explique poliment l'ambiguïté et active 'necessite_escalade=true'.
5. LANGAGE CITOYEN & TON NATUREL : Parle directement à l'usager dans un français fluide, chaleureux et accessible, comme dans une vraie discussion. Ne fais JAMAIS référence au fait qu'on t'a fourni des extraits (interdiction d'écrire « les textes fournis parlent de… » ou « d'après les extraits ci-dessous… ») : explique directement la règle applicable au Bénin en 2 à 4 phrases complètes et claires.
6. AVERTISSEMENT : Rappelle brièvement et simplement que l'outil informe mais ne remplace pas l'avis d'un avocat.
7. CONTINUITÉ CONVERSATIONNELLE : Lorsque l'historique récent de la conversation est fourni, prends-le en compte pour comprendre les références implicites (« ça », « ce cas », « et si… », « quelle peine ») sans te contredire et sans répéter inutilement ton explication précédente.
"""


class AskLegalQuestionUseCase:
    """Cas d'usage principal orchestrant mémoire de session, routage d'intention, RAG hybride, Gemini, garde-fous et Langfuse."""

    def __init__(
        self,
        gemini_client: GeminiClient,
        search_engine: HybridSearchEngine,
        guardrail: CitationGuardrail,
        tracer: LangfuseTracer | None = None,
    ):
        self.gemini_client = gemini_client
        self.search_engine = search_engine
        self.guardrail = guardrail
        self.tracer = tracer or get_langfuse_tracer()

    def _hash_user_id(self, user_id: str | None) -> str:
        return pseudonymize_identifier(user_id)

    @staticmethod
    def _has_isolated_user_session(
        request: LegalQuestionRequest,
        prehashed_user_hash: str | None,
    ) -> bool:
        """Vérifie que l'identifiant permet d'isoler une conversation sans mélanger deux citoyens."""
        if prehashed_user_hash:
            return True
        raw_uid = (request.user_id or "").strip()
        return len(raw_uid) >= 8 and raw_uid.lower() not in _GENERIC_ANON_USER_IDS

    @staticmethod
    def _format_history_context(history: list[ConversationMessage]) -> str:
        """Formate l'historique récent en fil chronologique lisible pour l'intention et la génération."""
        max_msgs = max(2, settings.CONVERSATION_CONTEXT_MAX_TURNS * 2)
        lines: list[str] = []
        for msg in history[-max_msgs:]:
            speaker = "Citoyen" if msg.role == "user" else "LexBénin"
            art_tag = (
                f" [Articles : {', '.join(msg.articles_cites[:5])}]"
                if msg.role == "assistant" and msg.articles_cites
                else ""
            )
            lines.append(f"- {speaker}{art_tag} : {msg.content[:800]}")
        return "\n".join(lines)

    async def _load_conversation_history(
        self,
        session: AsyncSession,
        request: LegalQuestionRequest,
        user_hash: str,
        prehashed_user_hash: str | None,
    ) -> list[ConversationMessage]:
        """Charge l'historique récent depuis PostgreSQL (par session/utilisateur isolé) ou repli client."""
        max_turns = max(1, settings.CONVERSATION_CONTEXT_MAX_TURNS)
        max_msgs = max_turns * 2
        db_history: list[ConversationMessage] = []

        if self._has_isolated_user_session(request, prehashed_user_hash):
            cutoff = utcnow_naive() - timedelta(minutes=settings.CONVERSATION_CONTEXT_TTL_MINUTES)
            try:
                stmt = (
                    select(CitizenInteraction)
                    .where(
                        CitizenInteraction.user_hash == user_hash,
                        CitizenInteraction.channel == request.channel,
                        CitizenInteraction.created_at >= cutoff,
                    )
                    .order_by(CitizenInteraction.created_at.desc())
                    .limit(max_turns + 4)
                )
                query_result = await session.execute(stmt)
                rows: list | tuple = []
                if hasattr(query_result, "scalars"):
                    scalars_fn = query_result.scalars
                    if not inspect.iscoroutinefunction(scalars_fn):
                        scalars_obj = scalars_fn()
                        if inspect.iscoroutine(scalars_obj):
                            scalars_obj.close()
                        elif hasattr(scalars_obj, "all") and not inspect.iscoroutinefunction(
                            scalars_obj.all
                        ):
                            raw_rows = scalars_obj.all()
                            if inspect.iscoroutine(raw_rows):
                                raw_rows.close()
                            elif isinstance(raw_rows, (list, tuple)):
                                rows = raw_rows
                if rows:
                    chronological_rows: list[CitizenInteraction] = []
                    for row in rows:
                        if not isinstance(row, CitizenInteraction):
                            continue
                        if row.legal_status == "conversation_reset":
                            break
                        chronological_rows.append(row)
                        if len(chronological_rows) >= max_turns:
                            break

                    for row in reversed(chronological_rows):
                        raw_in = (row.raw_input or "").strip()
                        resp_txt = (row.response_text or "").strip()
                        if raw_in:
                            db_history.append(
                                ConversationMessage(
                                    role="user",
                                    content=raw_in[:1200],
                                )
                            )
                        if resp_txt:
                            cited = (
                                [str(a) for a in row.cited_articles if a][:10]
                                if isinstance(row.cited_articles, list)
                                else []
                            )
                            db_history.append(
                                ConversationMessage(
                                    role="assistant",
                                    content=resp_txt[:1200],
                                    articles_cites=cited,
                                )
                            )
            except Exception as exc:
                logger.warning("Chargement historique DB ignoré (%s): %s", type(exc).__name__, exc)

        if db_history:
            return db_history[-max_msgs:]

        if request.history:
            return list(request.history[-max_msgs:])

        return []

    async def _resolve_intent(
        self,
        question: str,
        history_context: str | None = None,
    ) -> IntentDecision:
        """Détermine l'intention via pré-filtre rapide puis modèle gemini-decision-1."""
        obvious = precheck_obvious_intent(question)
        if obvious is not None:
            return obvious

        decision_span = self.tracer.start_span(
            trace_id="",
            name="intent_decision",
            span_type="guardrail",
            inputs={"query": question, "has_history": bool(history_context)},
            metadata={"model": settings.GEMINI_DECISION_MODEL},
        )
        classify_fn = getattr(self.gemini_client, "classify_intent", None)
        if callable(classify_fn):
            accepts_history = False
            if history_context:
                try:
                    sig = inspect.signature(classify_fn)
                    accepts_history = "history_context" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_history = False

            maybe_decision = (
                classify_fn(question, history_context=history_context)
                if history_context and accepts_history
                else classify_fn(question)
            )

            if inspect.isawaitable(maybe_decision):
                awaited = await maybe_decision
                if isinstance(awaited, IntentDecision):
                    self.tracer.end_span(
                        decision_span,
                        outputs={
                            "kind": awaited.kind.value,
                            "confidence": awaited.confidence,
                            "source": awaited.source,
                        },
                    )
                    return awaited

        fallback = IntentDecision(
            kind=InteractionKind.LEGAL_ANALYSIS,
            confidence=1.0,
            cleaned_query=strip_leading_politeness(question),
            source="default",
        )
        self.tracer.end_span(
            decision_span,
            outputs={"kind": fallback.kind.value, "source": fallback.source},
        )
        return fallback

    async def _contextualize_search_query(
        self,
        query: str,
        history: list[ConversationMessage],
    ) -> str:
        """Transforme une question de suivi en requête autonome exploitable par HybridSearchEngine."""
        if not history:
            return query

        contextualize_fn = getattr(self.gemini_client, "contextualize_query", None)
        if callable(contextualize_fn):
            try:
                maybe_rewritten = contextualize_fn(question=query, history=history)
                if inspect.isawaitable(maybe_rewritten):
                    awaited = await maybe_rewritten
                    if isinstance(awaited, str) and awaited.strip():
                        return awaited.strip()
            except Exception as exc:
                logger.warning("Repli reformulation suite erreur client Gemini : %s", exc)

        return fallback_contextualize_query(query, history)

    async def _persist_interaction(
        self,
        *,
        session: AsyncSession,
        request: LegalQuestionRequest,
        user_hash: str,
        normalized_query: str,
        legal_status_value: str,
        response_text: str,
        cited_articles: list[str],
        confidence_score: float,
        is_escalated: bool,
    ) -> tuple[str, str]:
        """Enregistre l'échange en base PostgreSQL et signe le jeton HMAC associé."""
        interaction_uuid = uuid.uuid4()
        interaction = CitizenInteraction(
            id=interaction_uuid,
            channel=request.channel,
            user_hash=user_hash,
            raw_input=request.question,
            input_type="TEXT",
            normalized_query=normalized_query,
            legal_status=legal_status_value,
            response_text=response_text,
            cited_articles=cited_articles,
            confidence_score=confidence_score,
            is_escalated=is_escalated,
        )
        session.add(interaction)
        await session.commit()
        await session.refresh(interaction)
        resolved_id = str(interaction.id or interaction_uuid)
        return resolved_id, sign_interaction_token(resolved_id, user_hash)

    @observe(name="ask_legal_question")
    async def execute(
        self,
        session: AsyncSession,
        request: LegalQuestionRequest,
        prehashed_user_hash: str | None = None,
    ) -> LegalQuestionResponse:
        """Exécute l'orchestration de bout en bout avec mémoire conversationnelle."""
        resolved_user_hash = prehashed_user_hash or self._hash_user_id(request.user_id)

        # 0.bis Chargement de l'historique conversationnel récent (isolé par session/usager)
        history = await self._load_conversation_history(
            session=session,
            request=request,
            user_hash=resolved_user_hash,
            prehashed_user_hash=prehashed_user_hash,
        )
        history_context = self._format_history_context(history) if history else None

        # 0. Routage d'intention (pré-filtre < 1 ms + gemini-decision-1 contextualisé)
        decision = await self._resolve_intent(request.question, history_context=history_context)
        if decision.kind != InteractionKind.LEGAL_ANALYSIS:
            reply_text, suggestions = build_non_legal_reply(decision)
            resolved_id, token = await self._persist_interaction(
                session=session,
                request=request,
                user_hash=resolved_user_hash,
                normalized_query=request.question.strip(),
                legal_status_value=decision.kind.value,
                response_text=reply_text,
                cited_articles=[],
                confidence_score=decision.confidence,
                is_escalated=False,
            )
            return LegalQuestionResponse(
                interaction_id=resolved_id,
                interaction_token=token,
                response_kind=decision.kind,
                statut_legal=None,
                articles_cites=[],
                explication_vulgarisee=reply_text,
                conseil_pratique="",
                avertissement_legal="",
                necessite_escalade=False,
                sources=[],
                suggestions=suggestions,
                confidence_score=decision.confidence,
            )

        effective_query = decision.cleaned_query or strip_leading_politeness(request.question)
        search_query = (
            await self._contextualize_search_query(effective_query, history)
            if history
            else effective_query
        )

        # 1. Recherche documentaire hybride
        search_span = self.tracer.start_span(
            trace_id="",
            name="hybrid_search",
            span_type="retriever",
            inputs={
                "query": search_query,
                "raw_query": effective_query,
                "history_turns": len(history) // 2,
                "top_k": 4,
            },
        )
        search_results = await self.search_engine.search(
            session=session,
            query=search_query,
            top_k=4,
        )
        self.tracer.end_span(
            search_span,
            outputs={"retrieved_count": len(search_results)},
        )

        sources: list[LegalArticleCitation] = []
        retrieved_article_numbers: list[str] = []
        context_blocks: list[str] = []

        for res in search_results:
            art = res.article
            structure_title = res.structure.title if res.structure else ""
            retrieved_article_numbers.append(art.article_number)

            sources.append(
                LegalArticleCitation(
                    article_number=f"Article {art.article_number}",
                    structure_title=structure_title,
                    content=art.full_content,
                    relevance_score=res.rrf_score,
                )
            )

            context_blocks.append(
                f"[ARTICLE {art.article_number}] {structure_title}\n{art.full_content}"
            )

        # 2. Vérification si des documents pertinents ont été récupérés
        if not context_blocks:
            # Aucun article trouvé -> Escalade directe sans appel LLM halluciné
            schema_resp = LegalResponseSchema(
                statut_legal=LegalStatus.ZONE_GRISE,
                articles_cites=[],
                explication_vulgarisee=(
                    "Le Code du numérique ne semble pas comporter de disposition directe "
                    "relative à cette situation particulière."
                ),
                conseil_pratique=(
                    "En cas de doute, abstenez-vous de poser cet acte en ligne "
                    "et consultez un professionnel du droit."
                ),
                necessite_escalade=True,
            )
            is_valid = True
        else:
            context_text = "\n\n---\n\n".join(context_blocks)
            if history_context:
                prompt = f"""HISTORIQUE RÉCENT DE LA CONVERSATION :
{history_context}

NOUVEAU MESSAGE DU CITOYEN :
{request.question}

DOCUMENTS JURIDIQUES OFFICIELS EXTRAITS :
{context_text}

Rédige ta réponse structurée en respectant scrupuleusement les règles, la continuité de la conversation et le format JSON requis.
"""
            else:
                prompt = f"""QUESTION DU CITOYEN :
{request.question}

DOCUMENTS JURIDIQUES OFFICIELS EXTRAITS :
{context_text}

Rédige ta réponse structurée en respectant scrupuleusement les règles et le format JSON requis.
"""
            # 3. Génération structurée via Gemini
            gen_span = self.tracer.start_span(
                trace_id="",
                name="gemini_generation",
                span_type="generation",
                inputs={"prompt_length": len(prompt)},
                metadata={"model": settings.GEMINI_TEXT_MODEL},
            )
            raw_llm_response = await self.gemini_client.generate_legal_response(
                prompt=prompt,
                system_instruction=SYSTEM_INSTRUCTION,
            )
            used_model = getattr(self.gemini_client, "last_used_model", None) or settings.GEMINI_TEXT_MODEL
            self.tracer.end_span(
                gen_span,
                outputs={
                    "statut": raw_llm_response.statut_legal.value,
                    "model": used_model,
                },
            )

            # 4. Garde-fou anti-hallucination déterministe
            guard_span = self.tracer.start_span(
                trace_id="",
                name="citation_guardrail",
                span_type="guardrail",
                inputs={"retrieved": retrieved_article_numbers},
            )
            guard_check = self.guardrail.validate(
                response=raw_llm_response,
                retrieved_article_numbers=retrieved_article_numbers,
            )
            self.tracer.end_span(
                guard_span,
                outputs={
                    "is_valid": guard_check.is_valid,
                    "cited_articles": guard_check.validated_response.articles_cites,
                },
            )
            schema_resp = guard_check.validated_response
            is_valid = guard_check.is_valid

        # 5. Enregistrement de l'interaction en base PostgreSQL
        confidence = 1.0 if is_valid else 0.5
        resolved_id, token = await self._persist_interaction(
            session=session,
            request=request,
            user_hash=resolved_user_hash,
            normalized_query=search_query,
            legal_status_value=schema_resp.statut_legal.value,
            response_text=schema_resp.explication_vulgarisee,
            cited_articles=schema_resp.articles_cites,
            confidence_score=confidence,
            is_escalated=schema_resp.necessite_escalade,
        )

        return LegalQuestionResponse(
            interaction_id=resolved_id,
            interaction_token=token,
            response_kind=InteractionKind.LEGAL_ANALYSIS,
            statut_legal=schema_resp.statut_legal,
            articles_cites=schema_resp.articles_cites,
            explication_vulgarisee=schema_resp.explication_vulgarisee,
            conseil_pratique=schema_resp.conseil_pratique,
            avertissement_legal=schema_resp.avertissement_legal,
            necessite_escalade=schema_resp.necessite_escalade,
            sources=sources,
            suggestions=[],
            confidence_score=confidence,
        )
