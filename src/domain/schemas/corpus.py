"""Schémas Pydantic v2 pour la prévisualisation, l'ingestion PDF/JSON et la gestion des lois."""

from typing import Literal

from pydantic import BaseModel, Field


class CorpusArticlePreviewSchema(BaseModel):
    """Aperçu tronqué d'un article extrait avant validation d'ingestion."""

    article_number: str
    title: str | None = None
    excerpt: str
    hierarchy_path: str = ""


class CorpusPreviewResponse(BaseModel):
    """Réponse de l'analyse à blanc d'un fichier PDF ou JSON de loi."""

    source_format: Literal["pdf", "json"]
    detected_code_name: str
    detected_official_reference: str
    detected_promulgation_date: str | None = None
    page_count: int = 0
    used_ocr: bool = False
    total_articles: int
    total_structures: int
    warnings: list[str] = Field(default_factory=list)
    sample_articles: list[CorpusArticlePreviewSchema] = Field(default_factory=list)


class CorpusUploadResponse(BaseModel):
    """Rapport d'ingestion PDF/JSON (rétro-compatible avec le contrat JSON existant)."""

    status: str = "success"
    law_version_id: str | None = None
    code_name: str
    official_reference: str
    total_articles: int
    created_articles: int
    updated_articles: int
    total_structures: int
    created_structures: int
    embeddings_status: Literal["queued", "completed", "skipped"] = "skipped"
    embeddings_queued: bool = False
    used_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)


class LawVersionSummarySchema(BaseModel):
    """Résumé d'une version de loi avec progression des embeddings vectoriels."""

    id: str
    code_name: str
    official_reference: str
    promulgation_date: str | None = None
    effective_date: str | None = None
    is_active: bool
    notes: str | None = None
    created_at: str
    articles_count: int = 0
    embeddings_count: int = 0


class LawVersionUpdateRequest(BaseModel):
    """Mise à jour du statut d'activation d'une version de loi."""

    is_active: bool
