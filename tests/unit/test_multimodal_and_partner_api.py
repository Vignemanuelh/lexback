import io
import uuid
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from src.core.database import get_db_session
from src.core.security import sign_interaction_token, utcnow_naive
from src.domain.entities.interaction import CitizenInteraction, LegalEscalation
from src.domain.entities.user import SecuritySettings, SessionState, User, UserRole, UserSession
from src.domain.schemas.rag import LegalArticleCitation, LegalQuestionResponse, LegalStatus
from src.main import app
from src.presentation.security import AuthContext, get_current_auth


def _make_auth_context(role: UserRole = UserRole.PARTNER_JURIST) -> AuthContext:
    now = utcnow_naive()
    user = User(
        id=uuid.uuid4(),
        username=f"user_{role.value}",
        email=f"{role.value}@lexbenin.bj",
        full_name="Me Karen Houndété",
        organization="Barreau du Bénin",
        role=role.value,
        password_hash="hashed",
        is_active=True,
        email_verified_at=now,
        two_factor_confirmed_at=now,
        created_at=now,
        updated_at=now,
    )
    sess = UserSession(
        id=uuid.uuid4(),
        user_id=user.id,
        token_hash="tok_hash",
        csrf_token="csrf_test",
        session_state=SessionState.ACTIVE.value,
        remember_me=False,
        created_at=now,
        last_seen_at=now,
        expires_at=now + timedelta(hours=8),
    )
    sec = SecuritySettings(
        id=1,
        session_cookie_name="lexbenin_session",
        pending_cookie_name="lexbenin_pending_2fa",
        session_ttl_minutes=480,
        session_remember_ttl_minutes=10080,
        pending_2fa_ttl_minutes=10,
        session_cookie_secure=False,
        session_cookie_samesite="lax",
        session_cookie_domain=None,
        password_min_length=12,
        max_failed_login_attempts=5,
        login_lockout_minutes=15,
        admin_invite_ttl_minutes=60,
        password_reset_ttl_minutes=15,
        otp_ttl_minutes=10,
        rate_limit_auth_per_min=10,
        rate_limit_invite_per_min=10,
        updated_at=now,
    )
    return AuthContext(user=user, session=sess, security_settings=sec)


@pytest.fixture(autouse=True)
def partner_auth_override():
    ctx = _make_auth_context(UserRole.PARTNER_JURIST)
    app.dependency_overrides[get_current_auth] = lambda: ctx
    yield ctx
    app.dependency_overrides.pop(get_current_auth, None)


@pytest.fixture(autouse=True)
def override_db():
    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    mock_result.scalar.return_value = 5
    mock_result.all.return_value = []
    mock_result.scalar_one_or_none.return_value = "Loi N° 2017-20 consolidée"
    mock_session.execute = AsyncMock(return_value=mock_result)
    mock_session.get = AsyncMock(return_value=None)
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    app.dependency_overrides[get_db_session] = lambda: mock_session
    yield mock_session
    app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_whisper")
async def test_ask_multimodal_audio():
    """Vérifie l'endpoint multimodal avec un fichier audio simulé."""
    dummy_resp = LegalQuestionResponse(
        interaction_id="uuid-multi-1",
        interaction_token="tok-1",
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 552"],
        explication_vulgarisee="La captation d'image sans consentement est interdite par la loi.",
        conseil_pratique="Demandez un accord écrit.",
        avertissement_legal="Outil de vulgarisation.",
        necessite_escalade=False,
        sources=[
            LegalArticleCitation(
                article_number="Article 552",
                structure_title="Atteintes à la vie privée",
                content="Texte 552",
                relevance_score=0.9,
            )
        ],
    )

    with patch(
        "src.presentation.api.v1.router.AskLegalQuestionUseCase.execute",
        new_callable=AsyncMock,
    ) as mock_exec:
        mock_exec.return_value = dummy_resp

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            dummy_audio = io.BytesIO(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00dummy_audio_bytes")
            files = {"file": ("note_vocale.ogg", dummy_audio, "audio/ogg")}
            data = {"channel": "WEB", "user_id": "citizen_test"}
            res = await ac.post("/api/v1/legal/ask/multimodal", files=files, data=data)

        assert res.status_code == 200
        resp_data = res.json()
        assert "statut_legal" in resp_data
        assert resp_data["detected_media_type"] == "audio"
        assert "explication_vulgarisee" in resp_data
        assert "articles_cites" in resp_data


@pytest.mark.asyncio
async def test_ask_multimodal_image():
    """Vérifie l'endpoint multimodal avec une capture d'écran simulée."""
    dummy_resp = LegalQuestionResponse(
        interaction_id="uuid-multi-2",
        interaction_token="tok-2",
        statut_legal=LegalStatus.A_RISQUE,
        articles_cites=["Article 558"],
        explication_vulgarisee="L'usurpation d'identité en ligne présente un risque pénal majeur.",
        conseil_pratique="Signalez le profil immédiatement.",
        avertissement_legal="Outil de vulgarisation.",
        necessite_escalade=True,
        sources=[],
    )

    with (
        patch(
            "src.infrastructure.vision.analyzer.VisionAnalyzer.analyze_image_file",
            new_callable=AsyncMock,
        ) as mock_analyze,
        patch(
            "src.presentation.api.v1.router.AskLegalQuestionUseCase.execute",
            new_callable=AsyncMock,
        ) as mock_exec,
    ):
        mock_analyze.return_value = {
            "extracted_text": "Compte piraté demandant de l'argent",
            "context": "Capture WhatsApp",
            "contains_identifiable_person": True,
            "is_potential_ai_or_manipulated": False,
            "formulated_question": "Un compte WhatsApp piraté extorque de l'argent.",
        }
        mock_exec.return_value = dummy_resp

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            dummy_image = io.BytesIO(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRdummy_png_bytes")
            files = {"file": ("capture.png", dummy_image, "image/png")}
            data = {"text_prompt": "Est-ce légal selon le code du numérique ?", "channel": "WEB"}
            res = await ac.post("/api/v1/legal/ask/multimodal", files=files, data=data)

        assert res.status_code == 200
        resp_data = res.json()
        assert "statut_legal" in resp_data
        assert resp_data["detected_media_type"] == "image"


@pytest.mark.asyncio
async def test_ask_multimodal_unsupported_format():
    """Vérifie le rejet HTTP 400 d'un format binaire non supporté."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        dummy_file = io.BytesIO(b"binary_executable_data")
        files = {"file": ("script.sh", dummy_file, "application/x-sh")}
        res = await ac.post("/api/v1/legal/ask/multimodal", files=files)

    assert res.status_code == 400
    assert "Format de fichier non pris en charge" in res.json()["detail"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("override_db")
async def test_partner_escalations_empty_returns_empty_list_no_demo_leak():
    """Vérifie que l'API ne renvoie jamais de fausses données de démonstration lorsque la DB est vide."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.get("/api/v1/legal/partner/escalations")

    assert res.status_code == 200
    assert res.json() == []


@pytest.mark.asyncio
async def test_partner_escalations_list_real_db_item(override_db):
    esc_id = uuid.uuid4()
    esc = LegalEscalation(
        id=esc_id,
        citizen_contact="+229 97 00 12 34",
        question_summary="Question citoyenne réelle",
        reason="ZONE_GRISE",
        status="PENDING",
        assigned_jurist="Me Karen Houndété",
        created_at=utcnow_naive(),
    )
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [esc]
    override_db.execute = AsyncMock(return_value=mock_result)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.get("/api/v1/legal/partner/escalations")

    assert res.status_code == 200
    items = res.json()
    assert len(items) == 1
    assert items[0]["id"] == str(esc_id)
    assert items[0]["status"] == "PENDING"


@pytest.mark.asyncio
async def test_partner_escalations_patch_and_auditor_forbidden(override_db):
    """Vérifie la mise à jour par un partner_jurist et le refus 403 pour un auditor."""
    esc_id = uuid.uuid4()
    esc = LegalEscalation(
        id=esc_id,
        citizen_contact="+229 97 00 12 34",
        question_summary="Demande réelle",
        reason="ZONE_GRISE",
        status="PENDING",
        created_at=utcnow_naive(),
    )
    override_db.get = AsyncMock(return_value=esc)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        payload = {
            "status": "IN_REVIEW",
            "assigned_jurist": "Me Karen Houndété",
            "jurist_response": "Dossier pris en charge pour orientation Barreau.",
        }
        res = await ac.patch(f"/api/v1/legal/partner/escalations/{esc_id}", json=payload)
        assert res.status_code == 200
        updated = res.json()
        assert updated["status"] == "IN_REVIEW"
        assert updated["assigned_jurist_id"] is not None

        # Passage au rôle auditor (lecture seule stricte)
        app.dependency_overrides[get_current_auth] = lambda: _make_auth_context(UserRole.AUDITOR)
        res_auditor_get = await ac.get("/api/v1/legal/partner/metrics")
        assert res_auditor_get.status_code == 200
        res_auditor_patch = await ac.patch(f"/api/v1/legal/partner/escalations/{esc_id}", json=payload)
        assert res_auditor_patch.status_code == 403


@pytest.mark.asyncio
@pytest.mark.usefixtures("override_db")
async def test_partner_metrics_real_db_values():
    """Vérifie les métriques calculées dynamiquement depuis la DB."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        res = await ac.get("/api/v1/legal/partner/metrics")

    assert res.status_code == 200
    data = res.json()
    assert data["total_escalations"] == 5
    assert data["pending_escalations"] == 5
    assert data["apdp_encrypted"] is True


@pytest.mark.asyncio
async def test_partner_endpoints_return_503_on_db_error():
    """Vérifie le statut 503 explicite en cas d'indisponibilité DB (zéro fausse donnée)."""
    from sqlalchemy.exc import OperationalError

    failing_session = AsyncMock()
    failing_session.execute = AsyncMock(
        side_effect=OperationalError("SELECT 1", {}, Exception("connection closed"))
    )
    app.dependency_overrides[get_db_session] = lambda: failing_session
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            metrics_res = await ac.get("/api/v1/legal/partner/metrics")
            esc_res = await ac.get("/api/v1/legal/partner/escalations")

        assert metrics_res.status_code == 503
        assert esc_res.status_code == 503
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_feedback_and_escalation_require_valid_interaction_token(override_db):
    """Vérifie qu'un tiers sans interaction_token valide ne peut ni voter ni lier une interaction."""
    inter_id = uuid.uuid4()
    interaction = CitizenInteraction(
        id=inter_id,
        channel="WEB",
        user_hash="abc123",
        raw_input="Question",
        input_type="TEXT",
        normalized_query="Question",
        legal_status="interdit",
        response_text="Réponse",
        cited_articles=["Article 552"],
        confidence_score=1.0,
        is_escalated=False,
        created_at=utcnow_naive(),
    )
    override_db.get = AsyncMock(return_value=interaction)
    valid_token = sign_interaction_token(str(inter_id), "abc123")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        bad_fb = await ac.post(
            "/api/v1/legal/feedback",
            json={"interaction_id": str(inter_id), "rating": 1, "feedback_token": "forged"},
        )
        assert bad_fb.status_code == 403

        ok_fb = await ac.post(
            "/api/v1/legal/feedback",
            json={"interaction_id": str(inter_id), "rating": 1, "feedback_token": valid_token},
        )
        assert ok_fb.status_code == 200

        bad_esc = await ac.post(
            "/api/v1/legal/escalate",
            json={
                "interaction_id": str(inter_id),
                "interaction_token": "wrong",
                "citizen_contact": "+229 97 00 00 00",
                "question_summary": "Résumé",
            },
        )
        assert bad_esc.status_code == 403

        ok_esc = await ac.post(
            "/api/v1/legal/escalate",
            json={
                "interaction_id": str(inter_id),
                "interaction_token": valid_token,
                "citizen_contact": "+229 97 00 00 00",
                "question_summary": "Résumé",
            },
        )
        assert ok_esc.status_code == 201


@pytest.mark.asyncio
async def test_ask_multimodal_ocr_failure_returns_503_or_uses_text_prompt():
    """Vérifie que /ask/multimodal renvoie HTTP 503 JSON (avec CORS) sans prompt ou bascule sur text_prompt."""
    dummy_resp = LegalQuestionResponse(
        interaction_id="uuid-multi-fallback",
        interaction_token="tok-fallback",
        statut_legal=LegalStatus.INTERDIT,
        articles_cites=["Article 552"],
        explication_vulgarisee="Réponse basée sur votre question écrite.",
        conseil_pratique="Conservez les preuves.",
        avertissement_legal="Outil de vulgarisation.",
        necessite_escalade=False,
        sources=[],
    )

    with (
        patch(
            "src.infrastructure.vision.analyzer.VisionAnalyzer.analyze_image_file",
            new_callable=AsyncMock,
            side_effect=RuntimeError("503 UNAVAILABLE"),
        ),
        patch(
            "src.presentation.api.v1.router.AskLegalQuestionUseCase.execute",
            new_callable=AsyncMock,
            return_value=dummy_resp,
        ),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            res_no_prompt = await ac.post(
                "/api/v1/legal/ask/multimodal",
                files={"file": ("capture.png", io.BytesIO(b"\x89PNG\r\n\x1a\n"), "image/png")},
                data={"channel": "WEB"},
            )
            assert res_no_prompt.status_code == 503

            res_with_prompt = await ac.post(
                "/api/v1/legal/ask/multimodal",
                files={"file": ("capture.png", io.BytesIO(b"\x89PNG\r\n\x1a\n"), "image/png")},
                data={"text_prompt": "Que risque l'auteur de ce chantage ?", "channel": "WEB"},
            )
            assert res_with_prompt.status_code == 200
            assert res_with_prompt.json()["explication_vulgarisee"] == "Réponse basée sur votre question écrite."
