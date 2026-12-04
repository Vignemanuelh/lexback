from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ConversationMessage(BaseModel):
    """Message d'historique récent transmis pour maintenir le fil d'une conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)
    articles_cites: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("content")
    @classmethod
    def _strip_non_empty_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Le message d'historique ne peut pas être vide.")
        return cleaned


class LegalStatus(StrEnum):
    """Statut juridique de l'action envisagée selon le Code du numérique."""

    AUTORISE = "autorisé"
    INTERDIT = "interdit"
    A_RISQUE = "à risque"
    ZONE_GRISE = "zone grise"


class InteractionKind(StrEnum):
    """Catégorie d'intention détectée pour adapter le routage et l'affichage."""

    LEGAL_ANALYSIS = "legal_analysis"
    CONVERSATIONAL = "conversational"
    CLARIFICATION_NEEDED = "clarification_needed"
    OUT_OF_SCOPE = "out_of_scope"


class ConversationSubtype(StrEnum):
    """Sous-catégorie des échanges purement conversationnels."""

    GREETING = "greeting"
    THANKS = "thanks"
    GOODBYE = "goodbye"
    ASSISTANT_INFO = "assistant_info"
    ACKNOWLEDGEMENT = "acknowledgement"


class LegalResponseSchema(BaseModel):
    """Schéma de sortie structuré imposé à Google Gemini."""

    statut_legal: LegalStatus = Field(
        description="Statut juridique clair de l'action selon le Code du numérique béninois."
    )
    articles_cites: list[str] = Field(
        default_factory=list,
        description=(
            "Liste exacte des numéros d'articles cités et applicables "
            "(ex: ['Article 550', 'Article 552'])."
        ),
    )
    explication_vulgarisee: str = Field(
        description=(
            "Explication pédagogique accessible au citoyen en français clair sans jargon inutile."
        )
    )
    conseil_pratique: str = Field(
        description="Conseil concret et opérationnel pour agir en toute légalité et sécurité."
    )
    avertissement_legal: str = Field(
        default=(
            "Cet assistant est un outil de vulgarisation et ne remplace pas un conseil "
            "juridique professionnel dispensé par un avocat."
        ),
        description="Mention obligatoire sur les limites de l'outil.",
    )
    necessite_escalade: bool = Field(
        default=False,
        description="Vrai si la situation est ambigüe, incertaine ou dépasse le champ couvert.",
    )


class LegalQuestionRequest(BaseModel):
    """Requête utilisateur envoyée à l'API."""

    question: str = Field(
        ..., min_length=1, max_length=2000, description="Question en langage naturel de l'usager."
    )
    user_id: str | None = Field(None, description="Identifiant usager (anonymisé ou session web).")
    channel: str = Field("WEB", description="Canal d'origine: WEB ou WHATSAPP.")
    history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=12,
        description="Historique récent de la conversation en cours (optionnel).",
    )

    @field_validator("question")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        """Supprime les espaces superflus et rejette les messages purement vides."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Le message ne peut pas être vide.")
        return cleaned


class LegalArticleCitation(BaseModel):
    """Extrait d'article retourné en source."""

    article_number: str
    structure_title: str | None = None
    content: str
    relevance_score: float


class LegalQuestionResponse(BaseModel):
    """Réponse complète transmise au client Web ou au bot WhatsApp."""

    interaction_id: str
    interaction_token: str | None = None
    response_kind: InteractionKind = InteractionKind.LEGAL_ANALYSIS
    statut_legal: LegalStatus | None = None
    articles_cites: list[str] = Field(default_factory=list)
    explication_vulgarisee: str
    conseil_pratique: str = ""
    avertissement_legal: str = ""
    necessite_escalade: bool = False
    sources: list[LegalArticleCitation] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    confidence_score: float = 1.0

    @model_validator(mode="after")
    def _enforce_legal_status_for_legal_analysis(self) -> "LegalQuestionResponse":
        """RG-JUR4 : Exige une qualification légale dès qu'une analyse juridique est rendue."""
        if self.response_kind == InteractionKind.LEGAL_ANALYSIS and self.statut_legal is None:
            raise ValueError(
                "statut_legal est obligatoire lorsque response_kind='legal_analysis'."
            )
        return self


class CitizenFeedbackRequest(BaseModel):
    """Signalement ou retour d'usager sur une réponse."""

    interaction_id: str
    feedback_token: str | None = Field(
        None, description="Jeton HMAC garantissant l'appartenance de l'interaction."
    )
    rating: int = Field(..., ge=-1, le=1, description="1 pour satisfaisant, -1 pour insatisfaisant")
    comment: str | None = Field(
        None, max_length=1000, description="Précision ou signalement d'erreur"
    )


class EscalationRequest(BaseModel):
    """Formulaire de mise en relation vers un juriste."""

    interaction_id: str | None = None
    interaction_token: str | None = Field(
        None, description="Jeton HMAC requis si interaction_id est renseigné."
    )
    citizen_contact: str = Field(..., description="Numéro de téléphone ou email de l'usager")
    question_summary: str = Field(..., description="Résumé de la situation à clarifier")
    reason: str = Field("ZONE_GRISE", description="Raison de l'escalade")


class MultimodalQuestionResponse(LegalQuestionResponse):
    """Réponse enrichie pour les requêtes citoyennes multimodales Web."""

    extracted_content: str | None = Field(
        None, description="Contenu brut extrait par transcription audio ou analyse OCR."
    )
    detected_media_type: str | None = Field(
        None, description="Type de média détecté : 'audio' ou 'image'."
    )


class EscalationUpdateRequest(BaseModel):
    """Mise à jour d'un dossier d'escalade par un juriste référent."""

    status: str | None = Field(None, description="Nouveau statut : PENDING, IN_REVIEW, RESOLVED, REJECTED")
    assigned_jurist: str | None = Field(None, description="Nom du juriste référent assigné")
    jurist_response: str | None = Field(None, description="Notes d'instruction ou avis formulé")


class EscalationItemResponse(BaseModel):
    """Fiche détaillée d'un dossier d'escalade citoyenne."""

    id: str
    interaction_id: str | None = None
    reference_number: str
    citizen_contact: str
    question_summary: str
    reason: str
    status: str
    assigned_jurist: str | None = None
    assigned_jurist_id: str | None = None
    jurist_response: str | None = None
    created_at: str
    resolved_at: str | None = None
    interaction_context: dict | None = None


class PartnerMetricsResponse(BaseModel):
    """Indicateurs d'audit et de performance juridique calculés depuis la base de données."""

    total_escalations: int = 0
    pending_escalations: int = 0
    in_review_escalations: int = 0
    resolved_escalations: int = 0
    average_sla_hours: float = 0.0
    sla_average_hours: float = 0.0
    monthly_requests: int = 0
    accuracy_rate: float = 100.0
    citation_verification_rate: float = 100.0
    grey_zone_escalation_rate: float = 0.0
    pending_audits_count: int = 0
    active_jurists_count: int = 0
    active_law_reference: str = "Loi N° 2017-20 consolidée"
    total_indexed_articles: int = 0
    apdp_encrypted: bool = True

