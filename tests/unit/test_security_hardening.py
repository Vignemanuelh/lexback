import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.core.config import Settings, get_settings
from src.core.security import utcnow_naive
from src.domain.entities.user import SecuritySettings, SessionState, User, UserRole, UserSession
from src.main import app

STRONG = "x" * 40


def _make(_env_file: str | None = None, **kwargs: Any) -> Settings:
    """Construit des Settings isolés du fichier .env (sauf fichier explicite)."""
    return Settings(_env_file=_env_file, **kwargs)  # type: ignore[call-arg]


def _prod(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "ENVIRONMENT": "production",
        "SECRET_KEY": STRONG,
        "WHATSAPP_APP_SECRET": "app-secret-real",
        "WHATSAPP_VERIFY_TOKEN": "verify-real",
        "DATABASE_URL": "postgresql+asyncpg://u:strongpw@db:5432/x",
        "CORS_ORIGINS": "https://lexbenin.emmanuelhoudji.com",
    }
    base.update(overrides)
    return _make(**base)


def _dummy_sec() -> SecuritySettings:
    return SecuritySettings(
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
        updated_at=utcnow_naive(),
    )


def test_production_valid_config_ok():
    s = _prod()
    assert s.docs_enabled is False
    assert s.cookie_secure is True
    assert s.get_cors_origins() == ["https://lexbenin.emmanuelhoudji.com"]


@pytest.mark.parametrize(
    "override",
    [
        {"SECRET_KEY": "super_secret_key_change_in_production_min_32_characters"},
        {"SECRET_KEY": "short"},
        {"WHATSAPP_APP_SECRET": "meta_app_secret_key_change_in_production"},
        {"WHATSAPP_VERIFY_TOKEN": "lexbenin_webhook_verify_token"},
        {"DATABASE_URL": "postgresql+asyncpg://lexbenin:lexbenin_secret_pass@db/x"},
        {"CORS_ORIGINS": "*"},
        {"SESSION_COOKIE_SAMESITE": "none", "SESSION_COOKIE_SECURE": False},
        {"PASSWORD_MIN_LENGTH": 6},
    ],
)
def test_production_rejects_insecure_values(override):
    with pytest.raises(ValidationError):
        _prod(**override)


def test_development_allows_defaults_and_docs():
    s = _make(ENVIRONMENT="development")
    assert s.docs_enabled is True
    assert s.cookie_secure is False


def test_docs_override():
    assert _prod(ENABLE_API_DOCS=True).docs_enabled is True


@pytest.mark.asyncio
async def test_corpus_upload_requires_key_or_admin_session(monkeypatch):
    monkeypatch.setattr(get_settings(), "ADMIN_API_KEY", "k")
    files = {"file": ("c.json", b"{}", "application/json")}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        with patch(
            "src.presentation.security.get_security_settings",
            new_callable=AsyncMock,
            return_value=_dummy_sec(),
        ):
            missing = await ac.post("/api/v1/legal/admin/corpus/upload", files=files)
        wrong = await ac.post(
            "/api/v1/legal/admin/corpus/upload", files=files, headers={"X-API-Key": "bad"}
        )
    assert missing.status_code == 401
    assert wrong.status_code == 401


@pytest.mark.asyncio
async def test_corpus_upload_disabled_without_configured_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "ADMIN_API_KEY", "")
    files = {"file": ("c.json", b"{}", "application/json")}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        res = await ac.post(
            "/api/v1/legal/admin/corpus/upload", files=files, headers={"X-API-Key": ""}
        )
    assert res.status_code == 503


@pytest.mark.asyncio
async def test_admin_panel_requires_login():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        res = await ac.get("/admin/", follow_redirects=False)
    assert res.status_code in (302, 303, 307)
    assert "login" in res.headers["location"]


@pytest.mark.asyncio
async def test_admin_panel_rejects_bad_login_and_allows_verified_admin_session():
    admin_user = User(
        id=uuid.uuid4(),
        username="superadmin",
        email="super@lexbenin.bj",
        role=UserRole.SUPER_ADMIN.value,
        password_hash="hashed",
        is_active=True,
        email_verified_at=utcnow_naive(),
        two_factor_confirmed_at=utcnow_naive(),
        created_at=utcnow_naive(),
        updated_at=utcnow_naive(),
    )
    active_sess = UserSession(
        id=uuid.uuid4(),
        user_id=admin_user.id,
        token_hash="h",
        csrf_token="csrf-123",
        session_state=SessionState.ACTIVE.value,
        remember_me=False,
        created_at=utcnow_naive(),
        last_seen_at=utcnow_naive(),
        expires_at=utcnow_naive(),
    )
    mock_db_ctx = MagicMock()
    mock_db_ctx.__aenter__ = AsyncMock(return_value=AsyncMock())
    mock_db_ctx.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("src.presentation.security.async_session_factory", return_value=mock_db_ctx),
        patch(
            "src.presentation.security.get_security_settings",
            new_callable=AsyncMock,
            return_value=_dummy_sec(),
        ),
        patch(
            "src.presentation.security.AuthService.login",
            new_callable=AsyncMock,
            side_effect=RuntimeError("bad creds"),
        ),
        patch(
            "src.presentation.security.AuthService.validate_session",
            new_callable=AsyncMock,
            return_value=(admin_user, active_sess),
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
            bad = await ac.post(
                "/admin/login",
                data={"username": "root", "password": "nope"},
                follow_redirects=False,
            )
            assert bad.status_code == 400

            ac.cookies.set("lexbenin_session", "valid-active-token")
            ok_admin = await ac.get("/admin/", follow_redirects=False)
            assert ok_admin.status_code == 200


@pytest.mark.asyncio
async def test_cors_blocks_unknown_origin():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        res = await ac.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers


@pytest.mark.asyncio
async def test_readiness_ok_and_down(monkeypatch):
    import src.main as main_mod

    ok_conn = MagicMock()
    ok_conn.execute = AsyncMock()
    ok_ctx = MagicMock()
    ok_ctx.__aenter__ = AsyncMock(return_value=ok_conn)
    ok_ctx.__aexit__ = AsyncMock(return_value=None)
    monkeypatch.setattr(main_mod, "async_engine", MagicMock(connect=lambda: ok_ctx))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        res = await ac.get("/health/ready")
        assert res.status_code == 200

        bad_ctx = MagicMock()
        bad_ctx.__aenter__ = AsyncMock(side_effect=RuntimeError("down"))
        bad_ctx.__aexit__ = AsyncMock(return_value=None)
        monkeypatch.setattr(main_mod, "async_engine", MagicMock(connect=lambda: bad_ctx))
        res = await ac.get("/health/ready")
        assert res.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/v1/legal/partner/escalations"),
        ("get", "/api/v1/legal/partner/metrics"),
        ("patch", "/api/v1/legal/partner/escalations/e0a1b2c3-d4e5-4a6b-8c7d-9e0f1a2b3c4d"),
        ("get", "/api/v1/auth/me"),
        ("get", "/api/v1/auth/sessions"),
        ("get", "/api/v1/admin/users"),
        ("get", "/api/v1/admin/security-settings"),
    ],
)
async def test_protected_routes_require_session(method, path):
    with patch(
        "src.presentation.security.get_security_settings",
        new_callable=AsyncMock,
        return_value=_dummy_sec(),
    ):
        kwargs: dict[str, Any] = {"json": {"status": "RESOLVED"}} if method == "patch" else {}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
            res = await getattr(ac, method)(path, **kwargs)
    assert res.status_code == 401


def test_settings_load_vault_rendered_env_file(tmp_path):
    """Le fichier rendu par Vault Agent (quotes simples, \\ et ' échappés) est lu fidèlement."""
    tricky = "L&xN'p$w\\d#1"
    escaped = tricky.replace("\\", "\\\\").replace("'", "\\'")
    env_file = tmp_path / "backend.env"
    env_file.write_text(
        f"SMTP_PASSWORD='{escaped}'\nADMIN_API_KEY='{'k' * 24}'\nGEMINI_API_KEY='abc'\n",
        encoding="utf-8",
    )
    s = _make(_env_file=str(env_file))
    assert tricky == s.SMTP_PASSWORD
    assert s.ADMIN_API_KEY == "k" * 24
    assert s.GEMINI_API_KEY == "abc"
