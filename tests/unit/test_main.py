import pytest
from httpx import ASGITransport, AsyncClient

from src.core.config import get_settings
from src.main import app


@pytest.fixture(autouse=True)
def _admin_api_key(monkeypatch):
    """Configure une clé d'administration de test."""
    monkeypatch.setattr(get_settings(), "ADMIN_API_KEY", "test-admin-key")


@pytest.mark.asyncio
async def test_health_check():
    """Vérifie le point d'accès /health via transport ASGI."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "service" in data


@pytest.mark.asyncio
async def test_faq_endpoint():
    """Vérifie le point d'accès /api/v1/legal/faq via transport ASGI."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/api/v1/legal/faq")
    assert response.status_code == 200
    items = response.json()
    assert isinstance(items, list)
    assert len(items) >= 3
    assert "question" in items[0]
    assert "statut_legal" in items[0]


@pytest.mark.asyncio
async def test_admin_corpus_upload_invalid_extension():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        files = {"file": ("code.txt", b"plain text content", "text/plain")}
        res = await ac.post(
            "/api/v1/legal/admin/corpus/upload", files=files, headers={"X-API-Key": "test-admin-key"}
        )
    assert res.status_code == 400
    assert "Seuls les fichiers .json" in res.json()["detail"]


@pytest.mark.asyncio
async def test_admin_corpus_upload_valid_json():
    import uuid
    from unittest.mock import AsyncMock, patch

    from src.application.use_cases.ingest_law import IngestionReport

    mock_report = IngestionReport(
        law_version_id=uuid.uuid4(),
        code_name="Code du numérique",
        official_reference="Loi 2017-20",
        total_articles=5,
        created_articles=5,
        updated_articles=0,
        total_structures=2,
        created_structures=2,
        embeddings_computed=0,
    )

    with patch(
        "src.application.use_cases.ingest_law.IngestLawUseCase.ingest_from_json",
        new_callable=AsyncMock,
        return_value=mock_report,
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            files = {"file": ("code.json", b'{"metadata": {}, "structures": []}', "application/json")}
            res = await ac.post(
            "/api/v1/legal/admin/corpus/upload", files=files, headers={"X-API-Key": "test-admin-key"}
        )

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        assert data["total_articles"] == 5
        assert data["created_articles"] == 5


@pytest.mark.asyncio
async def test_legal_public_endpoints_rate_limiting(monkeypatch):
    """Vérifie le plafonnement HTTP 429 sans requête DB sur /ask, /ask/stream et /ask/multimodal."""
    import io
    from unittest.mock import AsyncMock, patch

    from src.domain.schemas.rag import LegalArticleCitation, LegalQuestionResponse, LegalStatus
    from src.presentation.rate_limit import _MEMORY_BUCKETS

    _MEMORY_BUCKETS.clear()
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_LEGAL_PER_MIN", 2)

    dummy_resp = LegalQuestionResponse(
        interaction_id="uuid-rl-1",
        statut_legal=LegalStatus.AUTORISE,
        articles_cites=["Article 550"],
        explication_vulgarisee="Réponse autorisée.",
        conseil_pratique="Respectez les conditions.",
        avertissement_legal="Outil de vulgarisation.",
        necessite_escalade=False,
        sources=[
            LegalArticleCitation(
                article_number="Article 550",
                structure_title="Principes généraux",
                content="Contenu",
                relevance_score=0.95,
            )
        ],
    )

    try:
        with (
            patch(
                "src.presentation.rate_limit._check_redis_limit",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "src.presentation.api.v1.router.AskLegalQuestionUseCase.execute",
                new_callable=AsyncMock,
                return_value=dummy_resp,
            ),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                r1 = await ac.post("/api/v1/legal/ask", json={"question": "Est-ce légal ?"})
                assert r1.status_code == 200

                r2 = await ac.post(
                    "/api/v1/legal/ask/stream", json={"question": "Puis-je filmer ?"}
                )
                assert r2.status_code == 200

                r3 = await ac.post("/api/v1/legal/ask", json={"question": "Encore une question ?"})
                assert r3.status_code == 429
                assert "Trop de requêtes" in r3.json()["detail"]

                r4 = await ac.post(
                    "/api/v1/legal/ask/multimodal",
                    files={"file": ("capture.png", io.BytesIO(b"\x89PNG\r\n\x1a\n"), "image/png")},
                    data={"channel": "WEB"},
                )
                assert r4.status_code == 429
    finally:
        _MEMORY_BUCKETS.clear()
