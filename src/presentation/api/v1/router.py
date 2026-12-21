import asyncio
import contextlib
import json
import logging
import os
import tempfile
import uuid
from datetime import date, timedelta
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.application.guardrails.citation_guardrail import CitationGuardrail
from src.application.guardrails.intent_classifier import precheck_obvious_intent
from src.application.use_cases.ask_legal_question import AskLegalQuestionUseCase
from src.application.use_cases.ingest_law import IngestLawUseCase
from src.core.config import get_settings
from src.core.database import get_db_session
from src.core.security import utcnow_naive, verify_interaction_token
from src.domain.entities.interaction import CitizenInteraction, LegalEscalation
from src.domain.entities.law import ArticleEmbedding, LawVersion, LegalArticle
from src.domain.entities.user import AuditLog, User, UserRole
from src.domain.schemas.corpus import (
    CorpusPreviewResponse,
    CorpusUploadResponse,
    LawVersionSummarySchema,
    LawVersionUpdateRequest,
)
from src.domain.schemas.rag import (
    CitizenFeedbackRequest,
    ConversationMessage,
    EscalationItemResponse,
    EscalationRequest,
    EscalationUpdateRequest,
    InteractionKind,
    LegalQuestionRequest,
    LegalQuestionResponse,
    LegalStatus,
    MultimodalQuestionResponse,
    PartnerMetricsResponse,
)
from src.infrastructure.audio.transcriber import AudioTranscriber
from src.infrastructure.llm.gemini_client import GeminiClient
from src.infrastructure.observability.langfuse_tracer import get_langfuse_tracer
from src.infrastructure.search.hybrid_search import HybridSearchEngine
from src.infrastructure.vision.analyzer import VisionAnalyzer
from src.infrastructure.workers.enqueue import enqueue_corpus_embeddings_job
from src.infrastructure.workers.tasks import compute_law_version_embeddings
from src.presentation.rate_limit import rate_limit_static
from src.presentation.security import AuthContext, require_corpus_admin, require_roles

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/legal", tags=["Assistant Juridique Citoyen"])


def get_ask_use_case() -> AskLegalQuestionUseCase:
    gemini_client = GeminiClient()
    search_engine = HybridSearchEngine(gemini_client=gemini_client)
    guardrail = CitationGuardrail()
    return AskLegalQuestionUseCase(
        gemini_client=gemini_client,
        search_engine=search_engine,
        guardrail=guardrail,
    )


LEGAL_ASK_RATE_LIMIT = Depends(
    rate_limit_static("legal_ask", lambda: get_settings().RATE_LIMIT_LEGAL_PER_MIN)
)


@router.post(
    "/ask",
    response_model=LegalQuestionResponse,
    summary="Poser une question juridique sur une action envisagée",
    dependencies=[LEGAL_ASK_RATE_LIMIT],
)
async def ask_legal_question(
    request: LegalQuestionRequest,
    session: AsyncSession = Depends(get_db_session),
    use_case: AskLegalQuestionUseCase = Depends(get_ask_use_case),
) -> LegalQuestionResponse:
    """Interroge le moteur RAG officiel pour vérifier la conformité avec le Code du numérique."""
    try:
        return await use_case.execute(session=session, request=request)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors du traitement de la requête juridique : {e!s}",
        ) from e


@router.post(
    "/ask/stream",
    summary="Poser une question juridique avec réponse en flux continu (Server-Sent Events)",
    dependencies=[LEGAL_ASK_RATE_LIMIT],
)
async def ask_legal_question_stream(
    request: LegalQuestionRequest,
    session: AsyncSession = Depends(get_db_session),
    use_case: AskLegalQuestionUseCase = Depends(get_ask_use_case),
):
    """Interroge le moteur RAG et émet les étapes et tokens en temps réel via SSE."""

    async def event_generator():
        try:
            # Étape 1 : Statut initial adapté selon pré-filtre rapide
            obvious = precheck_obvious_intent(request.question)
            is_obvious_non_legal = (
                obvious is not None and obvious.kind != InteractionKind.LEGAL_ANALYSIS
            )
            yield (
                "data: "
                + json.dumps({
                    "type": "status",
                    "stage": "conversing" if is_obvious_non_legal else "searching",
                    "message": (
                        "Rédaction de la réponse..."
                        if is_obvious_non_legal
                        else "Analyse de votre message et recherche dans le Code du numérique..."
                    ),
                })
                + "\n\n"
            )

            response = await use_case.execute(session=session, request=request)

            # Étape 2 : Sources identifiées (uniquement pour une analyse juridique)
            if response.response_kind == InteractionKind.LEGAL_ANALYSIS and response.sources:
                yield (
                    "data: "
                    + json.dumps({
                        "type": "sources",
                        "articles": response.articles_cites,
                        "sources": [s.model_dump() for s in response.sources],
                    })
                    + "\n\n"
                )

            # Étape 3 : Émission progressive du texte
            words = response.explication_vulgarisee.split(" ")
            chunk = []
            for word in words:
                chunk.append(word)
                if len(chunk) >= 3:
                    yield (
                        "data: "
                        + json.dumps({
                            "type": "token",
                            "token": " ".join(chunk) + " ",
                        })
                        + "\n\n"
                    )
                    chunk = []
                    await asyncio.sleep(0.025)
            if chunk:
                yield (
                    "data: "
                    + json.dumps({
                        "type": "token",
                        "token": " ".join(chunk),
                    })
                    + "\n\n"
                )
                await asyncio.sleep(0.025)

            # Étape 4 : Événement complet
            yield (
                "data: "
                + json.dumps({
                    "type": "complete",
                    "response": response.model_dump(),
                })
                + "\n\n"
            )

        except Exception as err:
            logger.error(f"Erreur flux SSE: {err}", exc_info=True)
            yield (
                "data: "
                + json.dumps({
                    "type": "error",
                    "message": f"Erreur de traitement: {err!s}",
                })
                + "\n\n"
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/ask/multimodal",
    response_model=MultimodalQuestionResponse,
    summary="Interrogation citoyenne par note vocale ou capture d'écran",
    dependencies=[LEGAL_ASK_RATE_LIMIT],
)
async def ask_multimodal(
    file: UploadFile = File(...),
    text_prompt: str | None = Form(None),
    channel: str = Form("WEB"),
    user_id: str = Form("web_citizen"),
    history_json: str | None = Form(None),
    session: AsyncSession = Depends(get_db_session),
    use_case: AskLegalQuestionUseCase = Depends(get_ask_use_case),
):
    """Traite une note vocale ou une capture d'écran citoyenne avec suppression immédiate des médias (RG-JUR7)."""
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    audio_exts = {".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a", ".webm"}
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    is_audio = suffix in audio_exts or content_type.startswith("audio/")
    is_image = suffix in image_exts or content_type.startswith("image/")

    if not is_audio and not is_image:
        if "audio" in content_type:
            is_audio = True
            suffix = suffix or ".ogg"
        elif "image" in content_type:
            is_image = True
            suffix = suffix or ".png"
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Format de fichier non pris en charge. Veuillez transmettre un fichier audio ou une capture d'écran.",
            )

    media_bytes = await file.read()
    if len(media_bytes) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Fichier trop volumineux (taille maximale : 20 Mo).",
        )

    file_suffix = suffix or (".ogg" if is_audio else ".png")
    with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as tmp:
        tmp.write(media_bytes)
        tmp_path = tmp.name

    extracted_content = ""
    detected_media = "audio" if is_audio else "image"
    question_text = ""

    try:
        try:
            if is_audio:
                transcriber = AudioTranscriber()
                transcribed = await transcriber.transcribe_file(tmp_path)
                extracted_content = transcribed.strip()
                question_text = (
                    f"{text_prompt.strip()} {extracted_content}".strip()
                    if text_prompt and text_prompt.strip()
                    else extracted_content
                )
            else:
                analyzer = VisionAnalyzer()
                analysis = await analyzer.analyze_image_file(tmp_path)
                extracted_content = analysis.get("extracted_text", "")
                formulated = analysis.get("formulated_question", "")
                question_text = (
                    f"{text_prompt.strip()} Contexte capture : {formulated or extracted_content}".strip()
                    if text_prompt and text_prompt.strip()
                    else (formulated or extracted_content or "Analyse juridique de cette capture")
                )
        except Exception as exc:
            logger.warning("Échec analyse multimodale (%s) : %s", detected_media, exc)
            if text_prompt and text_prompt.strip():
                extracted_content = ""
                question_text = text_prompt.strip()
            else:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "Le service d'analyse multimodale est temporairement surchargé. "
                        "Veuillez réessayer dans quelques secondes ou formuler votre question par écrit."
                    ),
                ) from exc
    finally:
        # Règle non-négociable RG-JUR7 : suppression immédiate du média temporaire
        if os.path.exists(tmp_path):
            with contextlib.suppress(Exception):
                os.unlink(tmp_path)

    if not question_text:
        question_text = "Analyse de conformité selon le Code du numérique du Bénin."

    parsed_history: list[ConversationMessage] = []
    if history_json and history_json.strip():
        try:
            raw_hist = json.loads(history_json)
            if isinstance(raw_hist, list):
                for item in raw_hist[-12:]:
                    if isinstance(item, dict):
                        parsed_history.append(ConversationMessage.model_validate(item))
        except (ValueError, ValidationError):
            parsed_history = []

    req = LegalQuestionRequest(
        question=question_text,
        user_id=user_id,
        channel=channel,
        history=parsed_history,
    )
    try:
        result = await use_case.execute(session=session, request=req)
    except Exception as exc:
        logger.error("Erreur moteur RAG sur requête multimodale : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le moteur d'analyse juridique est momentanément indisponible. Veuillez réessayer.",
        ) from exc

    return MultimodalQuestionResponse(
        interaction_id=result.interaction_id,
        interaction_token=result.interaction_token,
        response_kind=result.response_kind,
        statut_legal=result.statut_legal,
        articles_cites=result.articles_cites,
        explication_vulgarisee=result.explication_vulgarisee,
        conseil_pratique=result.conseil_pratique,
        avertissement_legal=result.avertissement_legal,
        necessite_escalade=result.necessite_escalade,
        sources=result.sources,
        suggestions=result.suggestions,
        confidence_score=result.confidence_score,
        extracted_content=extracted_content,
        detected_media_type=detected_media,
    )


@router.post(
    "/feedback",
    status_code=status.HTTP_200_OK,
    summary="Signaler une réponse incorrecte ou envoyer une note de satisfaction",
)
async def submit_feedback(
    request: CitizenFeedbackRequest,
    session: AsyncSession = Depends(get_db_session),
):
    try:
        interaction_uuid = uuid.UUID(request.interaction_id)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="ID d'interaction invalide."
        ) from err

    interaction = await session.get(CitizenInteraction, interaction_uuid)
    if not interaction:
        raise HTTPException(status_code=404, detail="Interaction non trouvée.")

    if not verify_interaction_token(
        str(interaction.id), interaction.user_hash, request.feedback_token
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Jeton de session citoyenne manquant ou invalide pour cette interaction.",
        )

    interaction.user_feedback_rating = request.rating
    interaction.user_feedback_comment = request.comment
    await session.commit()

    tracer = get_langfuse_tracer()
    tracer.record_feedback(
        trace_id=request.interaction_id,
        rating=request.rating,
        comment=request.comment,
    )
    tracer.flush()

    return {"status": "success", "message": "Merci pour votre contribution citoyenne."}


@router.post(
    "/escalate",
    status_code=status.HTTP_201_CREATED,
    summary="Soumettre un formulaire de mise en relation avec un juriste référent",
)
async def create_escalation(
    request: EscalationRequest,
    session: AsyncSession = Depends(get_db_session),
):
    escalation = LegalEscalation(
        citizen_contact=request.citizen_contact,
        question_summary=request.question_summary,
        reason=request.reason,
        status="PENDING",
    )
    if request.interaction_id:
        try:
            interaction_uuid = uuid.UUID(request.interaction_id)
        except ValueError as err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="ID d'interaction invalide."
            ) from err

        interaction = await session.get(CitizenInteraction, interaction_uuid)
        if not interaction:
            raise HTTPException(status_code=404, detail="Interaction associée introuvable.")
        if not verify_interaction_token(
            str(interaction.id), interaction.user_hash, request.interaction_token
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Jeton de session citoyenne invalide pour lier cette interaction.",
            )
        escalation.interaction_id = interaction_uuid

    session.add(escalation)
    await session.commit()
    await session.refresh(escalation)

    return {
        "status": "success",
        "escalation_id": str(escalation.id),
        "message": "Votre demande a été transmise à notre juriste référent.",
    }


@router.get(
    "/partner/escalations",
    response_model=list[EscalationItemResponse],
    summary="Liste des demandes d'escalade pour les juristes référents et auditeurs",
    tags=["Espace Partenaire Juridique"],
)
async def list_partner_escalations(
    status_filter: str | None = None,
    search: str | None = None,
    _auth: AuthContext = Depends(
        require_roles(
            UserRole.AUDITOR,
            UserRole.PARTNER_JURIST,
            UserRole.ADMIN,
            UserRole.SUPER_ADMIN,
        )
    ),
    session: AsyncSession = Depends(get_db_session),
):
    stmt = (
        select(LegalEscalation)
        .options(selectinload(LegalEscalation.interaction))
        .order_by(LegalEscalation.created_at.desc())
    )
    if status_filter and status_filter.upper() != "ALL":
        stmt = stmt.where(LegalEscalation.status == status_filter.upper())
    if search and search.strip():
        s = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                LegalEscalation.citizen_contact.ilike(s),
                LegalEscalation.question_summary.ilike(s),
            )
        )

    try:
        result = await session.execute(stmt)
        items = list(result.scalars().all())
    except (SQLAlchemyError, OSError) as exc:
        logger.error("Erreur DB lors du chargement des escalades partenaire : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de données momentanément indisponible.",
        ) from exc

    output: list[EscalationItemResponse] = []
    for esc in items:
        ref_num = f"#BEN-2026-{str(esc.id)[:4].upper()}"
        interaction_ctx = None
        if esc.interaction:
            interaction_ctx = {
                "statut_legal": esc.interaction.legal_status,
                "articles_cites": esc.interaction.cited_articles or [],
                "explication_vulgarisee": esc.interaction.response_text,
            }
        output.append(
            EscalationItemResponse(
                id=str(esc.id),
                interaction_id=str(esc.interaction_id) if esc.interaction_id else None,
                reference_number=ref_num,
                citizen_contact=esc.citizen_contact,
                question_summary=esc.question_summary,
                reason=esc.reason,
                status=esc.status,
                assigned_jurist=esc.assigned_jurist,
                assigned_jurist_id=str(esc.assigned_jurist_id) if esc.assigned_jurist_id else None,
                jurist_response=esc.jurist_response,
                created_at=esc.created_at.isoformat() if esc.created_at else "",
                resolved_at=esc.resolved_at.isoformat() if esc.resolved_at else None,
                interaction_context=interaction_ctx,
            )
        )
    return output


@router.patch(
    "/partner/escalations/{escalation_id}",
    response_model=EscalationItemResponse,
    summary="Mise à jour d'un dossier d'escalade par le juriste référent (interdit aux auditeurs)",
    tags=["Espace Partenaire Juridique"],
)
async def update_partner_escalation(
    escalation_id: str,
    update_data: EscalationUpdateRequest,
    auth: AuthContext = Depends(
        require_roles(
            UserRole.PARTNER_JURIST,
            UserRole.ADMIN,
            UserRole.SUPER_ADMIN,
        )
    ),
    session: AsyncSession = Depends(get_db_session),
):
    try:
        parsed_uuid = uuid.UUID(escalation_id)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Identifiant d'escalade invalide.",
        ) from err

    esc = await session.get(LegalEscalation, parsed_uuid)
    if esc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dossier d'escalade introuvable.",
        )

    allowed_statuses = {"PENDING", "IN_REVIEW", "RESOLVED", "REJECTED"}
    if update_data.status:
        next_status = update_data.status.upper()
        if next_status not in allowed_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Statut d'escalade invalide.",
            )
        esc.status = next_status
        if next_status == "RESOLVED":
            esc.resolved_at = utcnow_naive()
        elif next_status in ("PENDING", "IN_REVIEW"):
            esc.resolved_at = None

    esc.updated_by_user_id = auth.user.id
    if update_data.assigned_jurist is not None:
        esc.assigned_jurist = update_data.assigned_jurist.strip() or None
        esc.assigned_jurist_id = auth.user.id
    elif esc.assigned_jurist_id is None:
        esc.assigned_jurist_id = auth.user.id
        if not esc.assigned_jurist:
            esc.assigned_jurist = auth.user.full_name or auth.user.username

    if update_data.jurist_response is not None:
        esc.jurist_response = update_data.jurist_response

    await session.commit()
    await session.refresh(esc)

    ref_num = f"#BEN-2026-{str(esc.id)[:4].upper()}"
    return EscalationItemResponse(
        id=str(esc.id),
        interaction_id=str(esc.interaction_id) if esc.interaction_id else None,
        reference_number=ref_num,
        citizen_contact=esc.citizen_contact,
        question_summary=esc.question_summary,
        reason=esc.reason,
        status=esc.status,
        assigned_jurist=esc.assigned_jurist,
        assigned_jurist_id=str(esc.assigned_jurist_id) if esc.assigned_jurist_id else None,
        jurist_response=esc.jurist_response,
        created_at=esc.created_at.isoformat() if esc.created_at else "",
        resolved_at=esc.resolved_at.isoformat() if esc.resolved_at else None,
    )


@router.get(
    "/partner/metrics",
    response_model=PartnerMetricsResponse,
    summary="Indicateurs réels d'audit et de performance juridique",
    tags=["Espace Partenaire Juridique"],
)
async def get_partner_metrics(
    _auth: AuthContext = Depends(
        require_roles(
            UserRole.AUDITOR,
            UserRole.PARTNER_JURIST,
            UserRole.ADMIN,
            UserRole.SUPER_ADMIN,
        )
    ),
    session: AsyncSession = Depends(get_db_session),
):
    now = utcnow_naive()
    thirty_days_ago = now - timedelta(days=30)

    try:
        total_esc = int((await session.execute(select(func.count(LegalEscalation.id)))).scalar() or 0)
        pending_esc = int(
            (
                await session.execute(
                    select(func.count(LegalEscalation.id)).where(LegalEscalation.status == "PENDING")
                )
            ).scalar()
            or 0
        )
        in_review_esc = int(
            (
                await session.execute(
                    select(func.count(LegalEscalation.id)).where(LegalEscalation.status == "IN_REVIEW")
                )
            ).scalar()
            or 0
        )
        resolved_esc = int(
            (
                await session.execute(
                    select(func.count(LegalEscalation.id)).where(LegalEscalation.status == "RESOLVED")
                )
            ).scalar()
            or 0
        )

        resolved_rows_res = await session.execute(
            select(LegalEscalation.created_at, LegalEscalation.resolved_at).where(
                LegalEscalation.status == "RESOLVED",
                LegalEscalation.resolved_at.is_not(None),
            )
        )
        resolved_rows = list(resolved_rows_res.all())
        durations_hours = [
            max(0.0, (row[1] - row[0]).total_seconds() / 3600.0)
            for row in resolved_rows
            if isinstance(row, tuple) and len(row) == 2 and row[0] and row[1]
        ]
        avg_sla = round(sum(durations_hours) / len(durations_hours), 2) if durations_hours else 0.0

        legal_statuses = [s.value for s in LegalStatus]
        monthly_req = int(
            (
                await session.execute(
                    select(func.count(CitizenInteraction.id)).where(
                        CitizenInteraction.created_at >= thirty_days_ago,
                        CitizenInteraction.legal_status.in_(legal_statuses),
                    )
                )
            ).scalar()
            or 0
        )
        total_interactions = int(
            (
                await session.execute(
                    select(func.count(CitizenInteraction.id)).where(
                        CitizenInteraction.legal_status.in_(legal_statuses)
                    )
                )
            ).scalar()
            or 0
        )
        escalated_interactions = int(
            (
                await session.execute(
                    select(func.count(CitizenInteraction.id)).where(
                        CitizenInteraction.legal_status.in_(legal_statuses),
                        CitizenInteraction.is_escalated.is_(True),
                    )
                )
            ).scalar()
            or 0
        )
        verified_interactions = int(
            (
                await session.execute(
                    select(func.count(CitizenInteraction.id)).where(
                        CitizenInteraction.legal_status.in_(legal_statuses),
                        CitizenInteraction.confidence_score >= 0.9,
                    )
                )
            ).scalar()
            or 0
        )
        total_articles = int(
            (
                await session.execute(
                    select(func.count(LegalArticle.id)).where(LegalArticle.is_in_force.is_(True))
                )
            ).scalar()
            or 0
        )
        active_jurists = int(
            (
                await session.execute(
                    select(func.count(User.id)).where(
                        User.is_active.is_(True),
                        User.email_verified_at.is_not(None),
                        User.role.in_(
                            [
                                UserRole.PARTNER_JURIST.value,
                                UserRole.ADMIN.value,
                                UserRole.SUPER_ADMIN.value,
                            ]
                        ),
                    )
                )
            ).scalar()
            or 0
        )
        law_ref_raw = (
            await session.execute(
                select(LawVersion.official_reference)
                .where(LawVersion.is_active.is_(True))
                .order_by(LawVersion.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
    except (SQLAlchemyError, OSError) as exc:
        logger.error("Erreur DB lors du chargement des métriques partenaire : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de données momentanément indisponible.",
        ) from exc

    grey_rate = (
        round((escalated_interactions / total_interactions) * 100.0, 1)
        if total_interactions > 0
        else 0.0
    )
    citation_rate = (
        round((verified_interactions / total_interactions) * 100.0, 1)
        if total_interactions > 0
        else 100.0
    )
    law_reference = law_ref_raw if isinstance(law_ref_raw, str) else "Loi N° 2017-20 consolidée"

    return PartnerMetricsResponse(
        total_escalations=total_esc,
        pending_escalations=pending_esc,
        in_review_escalations=in_review_esc,
        resolved_escalations=resolved_esc,
        average_sla_hours=avg_sla,
        sla_average_hours=avg_sla,
        monthly_requests=monthly_req,
        accuracy_rate=citation_rate,
        citation_verification_rate=citation_rate,
        grey_zone_escalation_rate=grey_rate,
        pending_audits_count=pending_esc,
        active_jurists_count=active_jurists,
        active_law_reference=law_reference,
        total_indexed_articles=total_articles,
        apdp_encrypted=True,
    )


@router.get("/faq", summary="Consulter la foire aux questions sur l'utilisation de LexBénin")
async def get_faq():
    """Renvoie les questions d'utilisation et de fonctionnement de la plateforme (style America.gov)."""
    return [
        {
            "question": "Qu'est-ce que LexBénin et quelle est sa mission ?",
            "statut_legal": "autorisé",
            "article": "Loi N° 2017-20 modifiée",
            "categorie": "Général & Mission",
            "reponse": (
                "LexBénin est un service civique d'intérêt général dédié à la vulgarisation "
                "et à la prévention juridique autour du Code du numérique béninois (Loi N° 2017-20 modifiée). "
                "Notre mission est de rendre le droit numérique compréhensible et accessible à chaque citoyen, "
                "professionnel et étudiant afin de prévenir les infractions et sécuriser leurs usages quotidiens."
            ),
            "resume": (
                "LexBénin est un service civique d'intérêt général dédié à la vulgarisation "
                "et à la prévention juridique autour du Code du numérique béninois (Loi N° 2017-20 modifiée)."
            ),
            "actionLabel": "Découvrir la mission & déontologie",
            "actionHref": "/a-propos",
        },
        {
            "question": "LexBénin est-il un service entièrement gratuit ?",
            "statut_legal": "autorisé",
            "article": "Plateforme civique",
            "categorie": "Général & Mission",
            "reponse": (
                "Oui, l'accès à LexBénin est 100 % gratuit pour tous les citoyens béninois, "
                "aussi bien sur le portail Web que sur WhatsApp. Il n'y a aucun abonnement, "
                "aucun paiement requis et aucune publicité."
            ),
            "resume": (
                "Oui, l'accès à LexBénin est 100 % gratuit pour tous les citoyens béninois, "
                "aussi bien sur le portail Web que sur WhatsApp. Zéro frais, zéro publicité."
            ),
            "actionLabel": "Interroger l'assistant sans frais",
            "actionHref": "/chat",
        },
        {
            "question": "L'assistant remplace-t-il un avocat ou un conseil juridique officiel ?",
            "statut_legal": "zone grise",
            "article": "Barreau du Bénin",
            "categorie": "Général & Mission",
            "reponse": (
                "Non. LexBénin est un outil citoyen de première orientation et d'information préventive. "
                "Ses réponses n'ont pas valeur d'avis juridique opposable ni de consultation officielle. "
                "En cas de litige avéré ou de plainte pénale, consultez un avocat ou une clinique juridique."
            ),
            "resume": (
                "Non. LexBénin informe et oriente mais ne remplace en aucun cas un avocat "
                "inscrit au Barreau du Bénin ni une consultation juridique personnalisée."
            ),
            "actionLabel": "Demander une assistance juridique",
            "actionHref": "/escalade",
        },
        {
            "question": "Comment fonctionne l'IA de LexBénin pour répondre aux questions ?",
            "statut_legal": "autorisé",
            "article": "RAG Hybride BM25 + pgvector",
            "categorie": "Fonctionnement de l'IA",
            "reponse": (
                "LexBénin repose sur une architecture RAG hybride. À chaque question, le moteur "
                "recherche simultanément dans les 646 articles du Code en combinant recherche lexicale "
                "(BM25) et recherche sémantique vectorielle (pgvector) avec synthèse vulgarisée par Gemini."
            ),
            "resume": (
                "LexBénin combine recherche par mots-clés (BM25) et sémantique (pgvector) "
                "sur les 646 articles du Code officiel avec synthèse vulgarisée par IA."
            ),
            "actionLabel": "Tester le moteur de recherche",
            "actionHref": "/chat",
        },
        {
            "question": "Comment mes données personnelles et ma vie privée sont-elles protégées (APDP) ?",
            "statut_legal": "autorisé",
            "article": "Conformité APDP",
            "categorie": "Confidentialité & APDP",
            "reponse": (
                "LexBénin applique les normes les plus strictes de l'Autorité de Protection des Données "
                "Personnelles (APDP). Vos identifiants sont pseudonymisés par empreinte SHA-256. "
                "Aucune donnée nominative n'est stockée en clair et aucun modèle public n'est entraîné."
            ),
            "resume": (
                "Conformité APDP stricte : anonymisation irréversible SHA-256, zéro revente "
                "de données et zéro entraînement public sur vos messages."
            ),
            "actionLabel": "Consulter la charte de confidentialité",
            "actionHref": "/a-propos",
        },
    ]


def _parse_optional_iso_date(raw_value: str | None) -> date | None:
    if not raw_value or not raw_value.strip():
        return None
    try:
        return date.fromisoformat(raw_value.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format de date invalide : '{raw_value}' (attendu AAAA-MM-JJ).",
        ) from exc


def _validate_corpus_extension(filename: str | None) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        return ".pdf"
    if lower.endswith(".json"):
        return ".json"
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Seuls les fichiers .pdf (ou .json structurés en mode avancé) sont acceptés pour l'ingestion.",
    )


@router.post(
    "/admin/corpus/preview",
    response_model=CorpusPreviewResponse,
    summary="Prévisualiser un corpus de loi PDF ou JSON sans écrire en base",
    tags=["Administration Corpus"],
    dependencies=[Depends(require_corpus_admin)],
)
async def preview_corpus(
    file: UploadFile = File(...),
):
    """Extrait à blanc les métadonnées, la hiérarchie et un échantillon des articles d'un PDF ou JSON."""
    suffix = _validate_corpus_extension(file.filename)
    settings = get_settings()
    max_bytes = settings.MAX_CORPUS_PDF_SIZE_MB * 1024 * 1024

    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Le fichier dépasse la taille maximale autorisée ({settings.MAX_CORPUS_PDF_SIZE_MB} Mo).",
        )

    tmp_path = ""
    with tempfile.NamedTemporaryFile(
        prefix="lexbenin_corpus_", suffix=suffix, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        use_case = IngestLawUseCase(gemini_client=GeminiClient())
        if suffix == ".pdf":
            preview = await use_case.preview_from_pdf(
                pdf_path=Path(tmp_path),
                filename=file.filename or "loi.pdf",
            )
        else:
            preview = await use_case.preview_from_json(
                json_path=Path(tmp_path),
                filename=file.filename or "corpus.json",
            )
        return CorpusPreviewResponse.model_validate(preview)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error("Erreur lors de la prévisualisation du corpus: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur d'analyse du document : {e!s}",
        ) from e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


@router.post(
    "/admin/corpus/upload",
    response_model=CorpusUploadResponse,
    summary="Charger ou mettre à jour un corpus de loi (PDF automatique ou JSON avancé)",
    tags=["Administration Corpus"],
)
async def upload_corpus(
    file: UploadFile = File(...),
    code_name: str | None = Form(default=None),
    official_reference: str | None = Form(default=None),
    promulgation_date: str | None = Form(default=None),
    effective_date: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    mode: str = Form(default="new_version"),
    target_law_version_id: str | None = Form(default=None),
    replace_same_code: bool = Form(default=True),
    activate: bool = Form(default=True),
    compute_embeddings: bool = Form(default=True),
    auth: AuthContext | None = Depends(require_corpus_admin),
    session: AsyncSession = Depends(get_db_session),
):
    """Ingère une nouvelle loi (PDF) ou un fichier JSON structuré avec calcul asynchrone des embeddings."""
    suffix = _validate_corpus_extension(file.filename)
    settings = get_settings()
    max_bytes = settings.MAX_CORPUS_PDF_SIZE_MB * 1024 * 1024

    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Le fichier dépasse la taille maximale autorisée ({settings.MAX_CORPUS_PDF_SIZE_MB} Mo).",
        )

    parsed_promulgation = _parse_optional_iso_date(promulgation_date)
    parsed_effective = _parse_optional_iso_date(effective_date)
    target_uuid: uuid.UUID | None = None
    if mode == "amend_version" and target_law_version_id:
        try:
            target_uuid = uuid.UUID(target_law_version_id.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Identifiant de la version de loi cible invalide.",
            ) from exc

    tmp_path = ""
    with tempfile.NamedTemporaryFile(
        prefix="lexbenin_corpus_", suffix=suffix, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        gemini_client = GeminiClient()
        use_case = IngestLawUseCase(gemini_client=gemini_client)
        if suffix == ".pdf":
            report = await use_case.ingest_from_pdf(
                session=session,
                pdf_path=Path(tmp_path),
                filename=file.filename or "loi.pdf",
                code_name=code_name,
                official_reference=official_reference,
                promulgation_date=parsed_promulgation,
                effective_date=parsed_effective,
                notes=notes,
                compute_embeddings=False,
                is_active=activate,
                replace_same_code=replace_same_code,
                target_law_version_id=target_uuid,
            )
        else:
            report = await use_case.ingest_from_json(
                session=session,
                json_path=Path(tmp_path),
                code_name=(code_name or "").strip() or "Code du numérique",
                official_reference=(official_reference or "").strip()
                or "Loi 2017-20 modifiée 2020-35",
                promulgation_date=parsed_promulgation or date(2018, 4, 20),
                effective_date=parsed_effective or date(2021, 1, 6),
                notes=notes,
                compute_embeddings=False,
            )

        # Journalisation d'audit
        if auth is not None and auth.user is not None:
            session.add(
                AuditLog(
                    event_type="corpus_uploaded",
                    actor_user_id=auth.user.id,
                    actor_email=auth.user.email,
                    details={
                        "filename": file.filename,
                        "source_format": suffix.lstrip("."),
                        "mode": mode,
                        "law_version_id": str(report.law_version_id),
                        "official_reference": report.official_reference,
                        "total_articles": report.total_articles,
                        "created_articles": report.created_articles,
                        "updated_articles": report.updated_articles,
                        "used_ocr": report.used_ocr,
                    },
                )
            )
            await session.commit()

        embeddings_queued = False
        embeddings_status: str = "skipped"
        if compute_embeddings and report.law_version_id:
            enqueued = await enqueue_corpus_embeddings_job(str(report.law_version_id))
            if enqueued:
                embeddings_queued = True
                embeddings_status = "queued"
            elif settings.ENVIRONMENT != "production":
                # Repli dev local lorsque Redis/Arq n'est pas lancé
                asyncio.create_task(
                    compute_law_version_embeddings({}, str(report.law_version_id))
                )
                embeddings_queued = True
                embeddings_status = "queued"

        return CorpusUploadResponse(
            status="success",
            law_version_id=str(report.law_version_id),
            code_name=report.code_name,
            official_reference=report.official_reference,
            total_articles=report.total_articles,
            created_articles=report.created_articles,
            updated_articles=report.updated_articles,
            total_structures=report.total_structures,
            created_structures=report.created_structures,
            embeddings_status=embeddings_status,  # type: ignore[arg-type]
            embeddings_queued=embeddings_queued,
            used_ocr=report.used_ocr,
            warnings=report.warnings,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error("Erreur lors de l'ingestion du corpus: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur d'ingestion : {e!s}",
        ) from e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


@router.get(
    "/admin/corpus/versions",
    response_model=list[LawVersionSummarySchema],
    summary="Lister les versions de lois et leur progression d'embeddings",
    tags=["Administration Corpus"],
    dependencies=[Depends(require_corpus_admin)],
)
async def list_corpus_versions(
    session: AsyncSession = Depends(get_db_session),
):
    """Retourne toutes les versions de lois enregistrées avec leurs compteurs d'articles et vecteurs."""
    stmt = select(LawVersion).order_by(LawVersion.is_active.desc(), LawVersion.created_at.desc())
    res = await session.execute(stmt)
    versions = list(res.scalars().all())
    if not versions:
        return []

    version_ids = [v.id for v in versions]
    articles_stmt = (
        select(LegalArticle.law_version_id, func.count(LegalArticle.id))
        .where(LegalArticle.law_version_id.in_(version_ids))
        .group_by(LegalArticle.law_version_id)
    )
    articles_counts = dict((await session.execute(articles_stmt)).all())

    embeddings_stmt = (
        select(LegalArticle.law_version_id, func.count(func.distinct(ArticleEmbedding.article_id)))
        .join(ArticleEmbedding, ArticleEmbedding.article_id == LegalArticle.id)
        .where(LegalArticle.law_version_id.in_(version_ids))
        .group_by(LegalArticle.law_version_id)
    )
    embeddings_counts = dict((await session.execute(embeddings_stmt)).all())

    return [
        LawVersionSummarySchema(
            id=str(v.id),
            code_name=v.code_name,
            official_reference=v.official_reference,
            promulgation_date=v.promulgation_date.isoformat() if v.promulgation_date else None,
            effective_date=v.effective_date.isoformat() if v.effective_date else None,
            is_active=v.is_active,
            notes=v.notes,
            created_at=v.created_at.isoformat() if v.created_at else "",
            articles_count=int(articles_counts.get(v.id, 0)),
            embeddings_count=int(embeddings_counts.get(v.id, 0)),
        )
        for v in versions
    ]


@router.patch(
    "/admin/corpus/versions/{version_id}",
    response_model=LawVersionSummarySchema,
    summary="Activer ou désactiver une version de loi",
    tags=["Administration Corpus"],
)
async def update_corpus_version(
    version_id: uuid.UUID,
    payload: LawVersionUpdateRequest,
    auth: AuthContext | None = Depends(require_corpus_admin),
    session: AsyncSession = Depends(get_db_session),
):
    """Permet à un administrateur d'activer ou d'archiver une version de loi."""
    stmt = select(LawVersion).where(LawVersion.id == version_id)
    res = await session.execute(stmt)
    law_version = res.scalars().first()
    if law_version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Version de loi introuvable.",
        )

    law_version.is_active = payload.is_active
    if auth is not None and auth.user is not None:
        session.add(
            AuditLog(
                event_type="corpus_uploaded",
                actor_user_id=auth.user.id,
                actor_email=auth.user.email,
                details={
                    "action": "toggle_active",
                    "law_version_id": str(law_version.id),
                    "official_reference": law_version.official_reference,
                    "is_active": law_version.is_active,
                },
            )
        )
    await session.commit()
    await session.refresh(law_version)

    articles_count = int(
        (
            await session.execute(
                select(func.count(LegalArticle.id)).where(
                    LegalArticle.law_version_id == law_version.id
                )
            )
        ).scalar()
        or 0
    )
    embeddings_count = int(
        (
            await session.execute(
                select(func.count(func.distinct(ArticleEmbedding.article_id)))
                .join(LegalArticle, ArticleEmbedding.article_id == LegalArticle.id)
                .where(LegalArticle.law_version_id == law_version.id)
            )
        ).scalar()
        or 0
    )
    return LawVersionSummarySchema(
        id=str(law_version.id),
        code_name=law_version.code_name,
        official_reference=law_version.official_reference,
        promulgation_date=(
            law_version.promulgation_date.isoformat() if law_version.promulgation_date else None
        ),
        effective_date=(
            law_version.effective_date.isoformat() if law_version.effective_date else None
        ),
        is_active=law_version.is_active,
        notes=law_version.notes,
        created_at=law_version.created_at.isoformat() if law_version.created_at else "",
        articles_count=articles_count,
        embeddings_count=embeddings_count,
    )


@router.post(
    "/admin/corpus/versions/{version_id}/reindex",
    summary="Relancer le calcul asynchrone des embeddings manquants d'une version de loi",
    tags=["Administration Corpus"],
    dependencies=[Depends(require_corpus_admin)],
)
async def reindex_corpus_version(
    version_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Enfile la tâche Arq de calcul des embeddings manquants pour la version demandée."""
    stmt = select(LawVersion).where(LawVersion.id == version_id)
    res = await session.execute(stmt)
    law_version = res.scalars().first()
    if law_version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Version de loi introuvable.",
        )

    settings = get_settings()
    enqueued = await enqueue_corpus_embeddings_job(str(law_version.id))
    if not enqueued and settings.ENVIRONMENT != "production":
        asyncio.create_task(compute_law_version_embeddings({}, str(law_version.id)))
        enqueued = True

    return {
        "status": "queued" if enqueued else "skipped",
        "law_version_id": str(law_version.id),
        "embeddings_queued": enqueued,
    }

