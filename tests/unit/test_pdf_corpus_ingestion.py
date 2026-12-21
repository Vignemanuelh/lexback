"""Tests unitaires et d'intégration pour l'ingestion directe de lois au format PDF."""

import uuid
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from src.application.use_cases.ingest_law import IngestionReport, IngestLawUseCase
from src.domain.entities.law import ArticleEmbedding, LawVersion, LegalArticle, LegalStructure
from src.infrastructure.ingestion.pdf_parser import (
    extract_text_from_pdf,
    parse_benin_law_text,
)
from src.main import app


def _make_fake_pdf_bytes(_text_stream: str = "") -> bytes:
    """Construit un PDF 1 page syntaxiquement valide via pypdf (texte vide pour simuler un scan)."""
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_parse_benin_law_text_extracts_metadata_hierarchy_and_full_articles():
    sample_text = """
    REPUBLIQUE DU BENIN
    LOI N° 2024-12 du 15 mai 2024
    portant protection des services numériques citoyens

    LIVRE I .......................... 1
    TITRE I .......................... 2
    Article 1er ...................... 3

    LIVRE I : Des principes généraux
    TITRE I : Dispositions liminaires

    Article 1er : Objet
    La présente loi régit les services numériques pu-
    blics en République du Bénin.

    Article 2 : Définitions
    Au sens de la présente loi, on entend par usager toute personne physique
    qui accède à un service numérique officiel.
    """
    doc = parse_benin_law_text(sample_text, filename="loi_2024_12.pdf")

    assert "2024-12" in doc.detected_official_reference
    assert doc.detected_promulgation_date == date(2024, 5, 15)
    assert "protection des services numériques" in doc.detected_code_name.lower()
    assert len(doc.articles) == 2
    assert doc.articles[0]["article_number"] == "1er"
    assert doc.articles[0]["title"] == "Objet"
    assert "publics" in doc.articles[0]["full_content"]
    assert "LIVRE I" in doc.articles[0]["hierarchy"]["path"]
    assert doc.articles[1]["article_number"] == "2"
    assert any("Sommaire" in w for w in doc.warnings)


def test_parse_benin_law_text_handles_real_loi_2020_pdf_if_present():
    real_pdf = Path(__file__).resolve().parents[3] / "loi-2020-35.pdf"
    if not real_pdf.is_file():
        pytest.skip("loi-2020-35.pdf absent hors workspace local")

    import asyncio

    extraction = asyncio.run(extract_text_from_pdf(real_pdf))
    assert extraction.page_count == 3
    assert len(extraction.text) > 500
    parsed = parse_benin_law_text(extraction.text, filename=real_pdf.name)
    assert parsed.detected_official_reference
    assert len(parsed.articles) >= 1


@pytest.mark.asyncio
async def test_extract_text_from_pdf_rejects_non_pdf(tmp_path: Path):
    bad_file = tmp_path / "fake.pdf"
    bad_file.write_bytes(b"not a pdf at all")

    with pytest.raises(ValueError, match="%PDF-"):
        await extract_text_from_pdf(bad_file)


@pytest.mark.asyncio
async def test_extract_text_from_pdf_triggers_ocr_fallback_on_scanned_pdf(tmp_path: Path):
    scanned = tmp_path / "scan.pdf"
    scanned.write_bytes(_make_fake_pdf_bytes(""))

    mock_response = MagicMock()
    mock_response.text = (
        "LOI N° 2026-01 du 10 janvier 2026 portant test OCR\n\n"
        "Article 1er : Objet\n"
        "Ceci est un texte juridique extrait intégralement par OCR multimodal Gemini."
    )
    mock_gemini = MagicMock()
    mock_gemini.client = MagicMock()

    with patch(
        "src.infrastructure.ingestion.pdf_parser.run_gemini_with_fallback",
        new_callable=AsyncMock,
        return_value=(mock_response, "gemini-3.5-flash-lite"),
    ):
        result = await extract_text_from_pdf(scanned, gemini_client=mock_gemini)

    assert result.used_ocr is True
    assert "Article 1er" in result.text
    assert any("OCR" in w for w in result.warnings)


class _MemScalars:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)

    def first(self) -> Any | None:
        return self._items[0] if self._items else None


class _MemResult:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def scalars(self) -> _MemScalars:
        return _MemScalars(self._items)


class _MemSession:
    def __init__(self) -> None:
        self.versions: list[LawVersion] = []
        self.structures: list[LegalStructure] = []
        self.articles: list[LegalArticle] = []
        self.embeddings: list[ArticleEmbedding] = []
        self.deleted_count = 0

    def add(self, obj: Any) -> None:
        if not getattr(obj, "id", None):
            obj.id = uuid.uuid4()
        if isinstance(obj, LawVersion) and obj not in self.versions:
            self.versions.append(obj)
        elif isinstance(obj, LegalStructure) and obj not in self.structures:
            self.structures.append(obj)
        elif isinstance(obj, LegalArticle) and obj not in self.articles:
            self.articles.append(obj)
        elif isinstance(obj, ArticleEmbedding) and obj not in self.embeddings:
            self.embeddings.append(obj)

    async def flush(self) -> None:
        pass

    async def commit(self) -> None:
        pass

    async def refresh(self, _obj: Any) -> None:
        pass

    async def execute(self, stmt: Any) -> _MemResult:
        if stmt.__class__.__name__ == "Delete":
            self.deleted_count += 1
            self.embeddings.clear()
            return _MemResult([])
        if hasattr(stmt, "column_descriptions") and stmt.column_descriptions:
            entity = stmt.column_descriptions[0].get("entity")
            if entity and issubclass(entity, LawVersion):
                return _MemResult(self.versions)
            if entity and issubclass(entity, LegalStructure):
                return _MemResult(self.structures)
            if entity and issubclass(entity, LegalArticle):
                return _MemResult(self.articles)
            if entity and issubclass(entity, ArticleEmbedding):
                return _MemResult(self.embeddings)
        return _MemResult([])


@pytest.mark.asyncio
async def test_ingest_articles_replaces_old_version_and_invalidates_changed_embedding():
    session = _MemSession()
    old_version = LawVersion(
        id=uuid.uuid4(),
        code_name="Code du numérique",
        official_reference="Loi 2017-20",
        is_active=True,
    )
    session.versions.append(old_version)
    existing_art = LegalArticle(
        id=uuid.uuid4(),
        law_version_id=old_version.id,
        article_number="1er",
        title="Ancien titre",
        full_content="Ancien texte.",
        is_in_force=True,
    )
    session.articles.append(existing_art)
    session.embeddings.append(
        ArticleEmbedding(
            id=uuid.uuid4(),
            article_id=existing_art.id,
            model_name="gemini-embedding-2",
            embedding=[0.1] * 768,
        )
    )

    mock_gemini = MagicMock()
    mock_gemini.get_embedding = AsyncMock(return_value=[0.2] * 768)
    use_case = IngestLawUseCase(gemini_client=mock_gemini)

    # 1. Mode amendement : invalide et recalcule l'embedding de l'article modifié
    report = await use_case.ingest_articles(
        session=session,  # type: ignore[arg-type]
        articles_data=[
            {
                "article_number": "1er",
                "title": "Nouveau titre",
                "full_content": "Nouveau texte amendé.",
                "amendment_notes": "Modifié par Loi 2026-02",
            }
        ],
        code_name="Code du numérique",
        official_reference="Loi 2026-02",
        target_law_version_id=old_version.id,
        compute_embeddings=True,
    )
    assert report.updated_articles == 1
    assert session.deleted_count == 1
    assert existing_art.amendment_notes == "Modifié par Loi 2026-02"
    assert len(session.embeddings) == 1

    # 2. compute_missing_embeddings ne recalcule pas un article déjà vectorisé
    mock_gemini.get_embedding.reset_mock()
    recomputed = await use_case.compute_missing_embeddings(
        session=session,  # type: ignore[arg-type]
        law_version_id=old_version.id,
    )
    assert recomputed == 0
    mock_gemini.get_embedding.assert_not_called()


@pytest.mark.asyncio
async def test_corpus_preview_and_upload_pdf_endpoints(monkeypatch):
    from src.core.config import get_settings

    monkeypatch.setattr(get_settings(), "ADMIN_API_KEY", "test-admin-key")
    pdf_bytes = _make_fake_pdf_bytes("LOI N 2024-12")
    preview_payload = {
        "source_format": "pdf",
        "detected_code_name": "Code test",
        "detected_official_reference": "Loi N° 2024-12",
        "detected_promulgation_date": "2024-05-15",
        "page_count": 1,
        "used_ocr": False,
        "total_articles": 2,
        "total_structures": 1,
        "warnings": [],
        "sample_articles": [
            {
                "article_number": "1er",
                "title": "Objet",
                "excerpt": "Texte test.",
                "hierarchy_path": "LIVRE I",
            }
        ],
    }
    mock_report = IngestionReport(
        law_version_id=uuid.uuid4(),
        code_name="Code test",
        official_reference="Loi N° 2024-12",
        total_articles=2,
        created_articles=2,
        updated_articles=0,
        total_structures=1,
        created_structures=1,
        embeddings_computed=0,
        used_ocr=False,
        warnings=[],
    )

    with (
        patch(
            "src.application.use_cases.ingest_law.IngestLawUseCase.preview_from_pdf",
            new_callable=AsyncMock,
            return_value=preview_payload,
        ),
        patch(
            "src.application.use_cases.ingest_law.IngestLawUseCase.ingest_from_pdf",
            new_callable=AsyncMock,
            return_value=mock_report,
        ),
        patch(
            "src.presentation.api.v1.router.enqueue_corpus_embeddings_job",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_enqueue,
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            prev_res = await ac.post(
                "/api/v1/legal/admin/corpus/preview",
                files={"file": ("loi.pdf", pdf_bytes, "application/pdf")},
                headers={"X-API-Key": "test-admin-key"},
            )
            assert prev_res.status_code == 200
            assert prev_res.json()["total_articles"] == 2
            assert prev_res.json()["detected_official_reference"] == "Loi N° 2024-12"

            up_res = await ac.post(
                "/api/v1/legal/admin/corpus/upload",
                files={"file": ("loi.pdf", pdf_bytes, "application/pdf")},
                data={
                    "code_name": "Code test",
                    "official_reference": "Loi N° 2024-12",
                    "mode": "new_version",
                    "compute_embeddings": "true",
                },
                headers={"X-API-Key": "test-admin-key"},
            )
            assert up_res.status_code == 200
            body = up_res.json()
            assert body["status"] == "success"
            assert body["embeddings_queued"] is True
            assert body["embeddings_status"] == "queued"
            mock_enqueue.assert_awaited_once_with(str(mock_report.law_version_id))
