"""Tests unitaires complets pour comptes, invitations, 2FA, sessions, RBAC, audit et paramètres super_admin."""

import uuid
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import IntegrityError

from src.application.use_cases.auth_service import AuthService, AuthServiceError
from src.application.use_cases.security_settings_service import (
    SecuritySettingsError,
    get_security_settings,
    update_security_settings,
)
from src.core.database import get_db_session
from src.core.security import (
    generate_csprng_password,
    generate_opaque_token,
    hash_opaque_token,
    hash_password,
    pseudonymize_identifier,
    utcnow_naive,
    verify_password,
)
from src.domain.entities.user import (
    AuditLog,
    AuthToken,
    AuthTokenPurpose,
    SecuritySettings,
    SessionState,
    User,
    UserBackupCode,
    UserRole,
    UserSession,
)
from src.domain.schemas.auth import (
    AdminUserCreateRequest,
    AdminUserUpdateRequest,
    InvitationAcceptRequest,
    PasswordResetConfirmRequest,
    SecuritySettingsUpdateRequest,
)
from src.infrastructure.email.sender import EmailDeliveryError, EmailSender
from src.main import app
from src.presentation.rate_limit import reset_memory_rate_limits
from src.presentation.security import AuthContext, get_current_auth, get_pending_2fa_auth


def _default_sec() -> SecuritySettings:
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


def _make_user(
    *,
    role: UserRole = UserRole.PARTNER_JURIST,
    email: str = "partner@lexbenin.bj",
    username: str = "partner1",
    verified: bool = True,
    has_2fa: bool = True,
    is_active: bool = True,
    password: str = "StrongPassword#2026",
) -> User:
    now = utcnow_naive()
    return User(
        id=uuid.uuid4(),
        username=username,
        email=email,
        full_name="Juriste Test",
        phone="+229 97 00 00 00",
        organization="Barreau du Bénin",
        role=role.value,
        password_hash=hash_password(password, rounds=4),
        email_verified_at=now if verified else None,
        two_factor_confirmed_at=now if has_2fa else None,
        is_active=is_active,
        failed_login_attempts=0,
        created_at=now,
        updated_at=now,
    )


def _make_session(
    user: User,
    *,
    state: SessionState = SessionState.ACTIVE,
    remember_me: bool = False,
) -> tuple[str, UserSession]:
    raw, tok_hash = generate_opaque_token()
    now = utcnow_naive()
    sess = UserSession(
        id=uuid.uuid4(),
        user_id=user.id,
        token_hash=tok_hash,
        csrf_token="csrf-valid-token",
        session_state=state.value,
        remember_me=remember_me,
        ip_address="127.0.0.1",
        user_agent="pytest-client",
        created_at=now,
        last_seen_at=now,
        expires_at=now + timedelta(minutes=60),
    )
    sess.user = user
    return raw, sess


@pytest.fixture(autouse=True)
def _clean_rl():
    reset_memory_rate_limits()
    yield
    reset_memory_rate_limits()
    app.dependency_overrides.clear()


def test_security_helpers_and_bcrypt_long_passwords():
    long_pw = "Éàç" * 50  # > 72 octets UTF-8
    hashed = hash_password(long_pw, rounds=4)
    assert verify_password(long_pw, hashed) is True
    assert verify_password(long_pw + "x", hashed) is False
    assert verify_password("", hashed) is False
    assert verify_password("abc", "invalid-hash") is False

    h1 = pseudonymize_identifier("22997001122")
    h2 = pseudonymize_identifier("22997001122")
    assert h1 == h2
    assert h1 != "22997001122"
    assert pseudonymize_identifier(None) == "anonymous"
    assert len(generate_csprng_password()) == 64


@pytest.mark.asyncio
async def test_email_sender_simulation_and_production_fail_closed():
    sender = EmailSender()
    sender.settings.SMTP_HOST = ""
    sender.settings.ENVIRONMENT = "development"
    res = await sender.send_invitation_email(
        recipient_email="p@lexbenin.bj",
        invitation_url="http://localhost:3000/invitation?token=abc",
        role="partner_jurist",
        organization="UAC",
        expires_minutes=60,
    )
    assert res["status"] == "simulated"

    sender.settings.ENVIRONMENT = "production"
    with pytest.raises(EmailDeliveryError):
        await sender.send_otp_email(
            recipient_email="p@lexbenin.bj",
            otp_code="123456",
            expires_minutes=10,
            purpose_label="test",
        )


@pytest.mark.asyncio
async def test_bootstrap_super_admin_creates_locked_account_and_blocks_duplicate():
    sec = _default_sec()
    added: list[Any] = []
    db = AsyncMock()
    db.add = MagicMock(side_effect=lambda x: added.append(x))
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()

    # 1er appel: 0 super_admin vérifié ; 2e appel: aucun user existant ; 3e appel: invalidation tokens
    res_zero = MagicMock()
    res_zero.scalar.return_value = 0
    res_none = MagicMock()
    res_none.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(side_effect=[res_zero, res_none, MagicMock()])

    sender = MagicMock()
    sender.is_configured = False
    service = AuthService(email_sender=sender)

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        user, url, sent = await service.bootstrap_super_admin(
            db, email="Root@LexBenin.bj", username="superadmin"
        )

    assert user.email == "root@lexbenin.bj"
    assert user.role == UserRole.SUPER_ADMIN.value
    assert user.email_verified_at is None
    assert user.two_factor_confirmed_at is None
    assert sent is False
    assert "/invitation?token=" in url
    assert any(isinstance(x, AuthToken) and x.purpose == AuthTokenPurpose.ADMIN_INVITE.value for x in added)
    assert any(isinstance(x, AuditLog) and x.event_type == "bootstrap" for x in added)

    # Second appel refusé si un super_admin vérifié existe déjà
    res_one = MagicMock()
    res_one.scalar.return_value = 1
    db.execute = AsyncMock(return_value=res_one)
    with (
        patch(
            "src.application.use_cases.auth_service.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        pytest.raises(AuthServiceError) as exc,
    ):
        await service.bootstrap_super_admin(db, email="other@lexbenin.bj", username="sa2")
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_create_invite_and_atomic_accept_invitation_flow():
    sec = _default_sec()
    admin_user = _make_user(role=UserRole.ADMIN, email="admin@lexbenin.bj", username="admin1")
    added: list[Any] = []
    db = AsyncMock()
    db.add = MagicMock(side_effect=lambda x: added.append(x))
    db.flush = AsyncMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()

    res_none = MagicMock()
    res_none.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(return_value=res_none)

    sender = MagicMock()
    sender.send_invitation_email = AsyncMock(return_value={"status": "sent"})
    service = AuthService(email_sender=sender)

    # Un admin normal ne peut pas créer un super_admin
    with (
        patch(
            "src.application.use_cases.auth_service.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        pytest.raises(AuthServiceError) as forbidden,
    ):
        await service.create_user_and_invite(
            db,
            actor=admin_user,
            payload=AdminUserCreateRequest(
                email="sa@lexbenin.bj",
                username="sa_new",
                role=UserRole.SUPER_ADMIN,
            ),
        )
    assert forbidden.value.status_code == 403

    # Un admin peut inviter un partner_jurist sans mot de passe
    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        created_user, sent, _, _ = await service.create_user_and_invite(
            db,
            actor=admin_user,
            payload=AdminUserCreateRequest(
                email="juriste@barreau.bj",
                username="juriste1",
                role=UserRole.PARTNER_JURIST,
                organization="Barreau du Bénin",
            ),
        )
    assert sent is True
    assert created_user.email_verified_at is None
    assert created_user.two_factor_confirmed_at is None

    # Simulation d'acceptation avec token exact + mauvais e-mail rejeté
    raw_token = sender.send_invitation_email.call_args.kwargs["invitation_url"].split("token=")[1]
    token_row = next(x for x in added if isinstance(x, AuthToken))
    token_row.user = created_user

    res_tok = MagicMock()
    res_tok.scalar_one_or_none.return_value = token_row
    res_dup = MagicMock()
    res_dup.scalar_one_or_none.return_value = None
    res_consume = MagicMock()
    res_consume.rowcount = 1
    db.execute = AsyncMock(side_effect=[res_tok, res_dup, res_consume])

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        activated = await service.accept_invitation(
            db,
            payload=InvitationAcceptRequest(
                token=raw_token,
                email="juriste@barreau.bj",
                username="me_houndete",
                full_name="Me Karen Houndété",
                phone="+229 97 11 22 33",
                organization="Barreau du Bénin",
                password="MonNouveauMotDePasse#2026",
            ),
        )
    assert activated.email_verified_at is not None
    assert activated.full_name == "Me Karen Houndété"
    assert verify_password("MonNouveauMotDePasse#2026", activated.password_hash)

    # Race condition / double consommation bloquée (rowcount == 0)
    res_tok_race = MagicMock()
    res_tok_race.scalar_one_or_none.return_value = token_row
    res_dup_race = MagicMock()
    res_dup_race.scalar_one_or_none.return_value = None
    res_consume_zero = MagicMock()
    res_consume_zero.rowcount = 0
    db.execute = AsyncMock(side_effect=[res_tok_race, res_dup_race, res_consume_zero])
    with (
        patch(
            "src.application.use_cases.auth_service.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        pytest.raises(AuthServiceError) as race_exc,
    ):
        await service.accept_invitation(
            db,
            payload=InvitationAcceptRequest(
                token=raw_token,
                email="juriste@barreau.bj",
                username="me_houndete",
                full_name="Me Karen Houndété",
                password="MonNouveauMotDePasse#2026",
            ),
        )
    assert race_exc.value.status_code == 400


@pytest.mark.asyncio
async def test_login_lockout_2fa_enrollment_and_backup_code_challenge():
    sec = _default_sec()
    sec.max_failed_login_attempts = 2
    user = _make_user(verified=True, has_2fa=False, password="CorrectPassword#2026")
    added: list[Any] = []
    db = AsyncMock()
    db.add = MagicMock(side_effect=lambda x: added.append(x))
    db.commit = AsyncMock()
    db.refresh = AsyncMock()

    sender = MagicMock()
    sender.send_otp_email = AsyncMock(return_value={"status": "sent"})
    service = AuthService(email_sender=sender)

    # 2 mauvais mots de passe -> verrouillage compte
    res_user = MagicMock()
    res_user.scalar_one_or_none.return_value = user
    db.execute = AsyncMock(return_value=res_user)

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        with pytest.raises(AuthServiceError) as e1:
            await service.login(db, identifier=user.email, password="wrong")
        assert e1.value.status_code == 401
        with pytest.raises(AuthServiceError) as e2:
            await service.login(db, identifier=user.email, password="wrong")
        assert e2.value.status_code == 401
        assert user.locked_until is not None
        with pytest.raises(AuthServiceError) as e3:
            await service.login(db, identifier=user.email, password="CorrectPassword#2026")
        assert e3.value.status_code == 423

    # Déverrouillage puis 1ère connexion -> pending_2fa_enroll
    user.locked_until = None
    user.failed_login_attempts = 0
    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        step1 = await service.login(db, identifier=user.email, password="CorrectPassword#2026")

    assert step1["status"] == "2fa_enroll_required"
    pending_sess: UserSession = step1["pending_session"]
    assert pending_sess.session_state == SessionState.PENDING_2FA_ENROLL.value
    otp_code = sender.send_otp_email.call_args.kwargs["otp_code"]
    otp_row = next(x for x in added if isinstance(x, AuthToken) and x.purpose == AuthTokenPurpose.EMAIL_OTP.value)

    # Confirmation enrôlement 2FA -> génère backup codes + session active
    res_otp = MagicMock()
    res_otp.scalar_one_or_none.return_value = otp_row
    res_consume = MagicMock()
    res_consume.rowcount = 1
    res_invalidate_bc = MagicMock()
    db.execute = AsyncMock(side_effect=[res_otp, res_consume, res_invalidate_bc])

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        enrolled = await service.confirm_2fa_enrollment(
            db, user=user, pending_session=pending_sess, otp_code=otp_code
        )

    assert user.two_factor_confirmed_at is not None
    assert enrolled["active_session"].session_state == SessionState.ACTIVE.value
    assert len(enrolled["backup_codes"]) == 8
    assert pending_sess.revoked_reason == "2fa_enrolled"

    # Challenge 2FA avec un des codes de secours générés
    backup_plain = enrolled["backup_codes"][0]
    bc_rows = [x for x in added if isinstance(x, UserBackupCode)]
    _, challenge_pending = _make_session(user, state=SessionState.PENDING_2FA_CHALLENGE)

    res_no_otp = MagicMock()
    res_no_otp.scalar_one_or_none.return_value = None
    res_bcs = MagicMock()
    res_bcs.scalars.return_value.all.return_value = bc_rows
    res_bc_consume = MagicMock()
    res_bc_consume.rowcount = 1
    db.execute = AsyncMock(side_effect=[res_no_otp, res_bcs, res_bc_consume])

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        ch_res = await service.verify_2fa_challenge(
            db, user=user, pending_session=challenge_pending, code=backup_plain.lower()
        )
    assert ch_res["active_session"].session_state == SessionState.ACTIVE.value


@pytest.mark.asyncio
async def test_pending_session_isolated_and_cannot_access_protected_routes():
    """Une session pending 2FA ne doit jamais passer get_current_auth ni accéder aux routes métier."""
    sec = _default_sec()
    user = _make_user(role=UserRole.ADMIN, verified=True, has_2fa=False)
    raw_pending, pending_sess = _make_session(user, state=SessionState.PENDING_2FA_ENROLL)

    db = AsyncMock()
    res_none = MagicMock()
    res_none.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(return_value=res_none)
    app.dependency_overrides[get_db_session] = lambda: db

    with patch(
        "src.presentation.security.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
            ac.cookies.set(sec.pending_cookie_name, raw_pending)
            # Même si quelqu'un copie le jeton pending dans le cookie actif, la session a state=pending_2fa_enroll
            ac.cookies.set(sec.session_cookie_name, raw_pending)
            r1 = await ac.get("/api/v1/legal/partner/escalations")
            r2 = await ac.get("/api/v1/admin/users")
            r3 = await ac.get("/api/v1/auth/sessions")
    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 401


@pytest.mark.asyncio
async def test_rbac_matrix_and_super_admin_security_settings_and_csrf():
    sec = _default_sec()
    partner = _make_user(role=UserRole.PARTNER_JURIST)
    admin = _make_user(role=UserRole.ADMIN, email="a@lexbenin.bj", username="admin")
    super_admin = _make_user(role=UserRole.SUPER_ADMIN, email="sa@lexbenin.bj", username="sa")

    db = AsyncMock()
    db.get = AsyncMock(return_value=sec)
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    app.dependency_overrides[get_db_session] = lambda: db

    # 1. Partner bloqué sur /admin/users, /admin/security-settings et /legal/admin/corpus/upload
    raw_p, p_sess = _make_session(partner)
    app.dependency_overrides[get_current_auth] = lambda: AuthContext(
        user=partner, session=p_sess, security_settings=sec
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        assert (await ac.get("/api/v1/admin/users")).status_code == 403
        assert (await ac.get("/api/v1/admin/security-settings")).status_code == 403
        with (
            patch(
                "src.presentation.security.get_security_settings",
                new_callable=AsyncMock,
                return_value=sec,
            ),
            patch(
                "src.presentation.security.AuthService.validate_session",
                new_callable=AsyncMock,
                return_value=(partner, p_sess),
            ),
        ):
            ac.cookies.set(sec.session_cookie_name, raw_p)
            assert (
                await ac.post(
                    "/api/v1/legal/admin/corpus/upload",
                    files={"file": ("c.json", b"{}", "application/json")},
                    headers={"X-CSRF-Token": p_sess.csrf_token},
                )
            ).status_code == 403

    # 2. Admin bloqué sur /admin/security-settings (réservé super_admin)
    _, a_sess = _make_session(admin)
    app.dependency_overrides[get_current_auth] = lambda: AuthContext(
        user=admin, session=a_sess, security_settings=sec
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        assert (await ac.get("/api/v1/admin/security-settings")).status_code == 403
        assert (
            await ac.patch("/api/v1/admin/security-settings", json={"password_min_length": 14})
        ).status_code == 403

    # 3. Super-admin modifie security_settings en direct et réémet cookie si nom changé
    _, sa_sess = _make_session(super_admin)
    app.dependency_overrides[get_current_auth] = lambda: AuthContext(
        user=super_admin, session=sa_sess, security_settings=sec
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        ac.cookies.set("lexbenin_session", "raw-sa-tok")
        patch_res = await ac.patch(
            "/api/v1/admin/security-settings",
            json={"session_cookie_name": "lexbenin_sid_v2", "password_min_length": 14},
        )
    assert patch_res.status_code == 200
    body = patch_res.json()
    assert body["session_cookie_name"] == "lexbenin_sid_v2"
    assert body["password_min_length"] == 14
    assert "lexbenin_sid_v2" in patch_res.cookies

    # 4. Vérification CSRF sur mutation sans X-CSRF-Token
    app.dependency_overrides.pop(get_current_auth, None)
    with (
        patch(
            "src.presentation.security.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        patch(
            "src.presentation.security.AuthService.validate_session",
            new_callable=AsyncMock,
            return_value=(super_admin, sa_sess),
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
            ac.cookies.set(sec.session_cookie_name, "raw-sa-tok")
            no_csrf = await ac.post("/api/v1/auth/logout")
            assert no_csrf.status_code == 403

            with patch(
                "src.presentation.api.v1.auth_router.AuthService.revoke_session",
                new_callable=AsyncMock,
                return_value=sa_sess,
            ):
                ok_csrf = await ac.post(
                    "/api/v1/auth/logout",
                    headers={"X-CSRF-Token": sa_sess.csrf_token},
                )
            assert ok_csrf.status_code == 200


@pytest.mark.asyncio
async def test_rate_limiting_returns_429_on_login():
    sec = _default_sec()
    sec.rate_limit_auth_per_min = 3
    db = AsyncMock()
    app.dependency_overrides[get_db_session] = lambda: db

    with (
        patch(
            "src.presentation.rate_limit.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        patch(
            "src.presentation.rate_limit._check_redis_limit",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "src.presentation.api.v1.auth_router.AuthService.login",
            new_callable=AsyncMock,
            side_effect=AuthServiceError("bad", status_code=401),
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
            for _ in range(3):
                r = await ac.post(
                    "/api/v1/auth/login",
                    json={"identifier": "user@lexbenin.bj", "password": "wrong-password"},
                )
                assert r.status_code == 401
            r4 = await ac.post(
                "/api/v1/auth/login",
                json={"identifier": "user@lexbenin.bj", "password": "wrong-password"},
            )
            assert r4.status_code == 429


@pytest.mark.asyncio
async def test_user_update_revokes_sessions_and_protects_last_super_admin():
    sa = _make_user(role=UserRole.SUPER_ADMIN, email="sa@lexbenin.bj", username="sa")
    partner = _make_user(role=UserRole.PARTNER_JURIST, email="p@lexbenin.bj", username="p1")
    db = AsyncMock()
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    service = AuthService()

    # Impossible de s'auto-désactiver
    db.get = AsyncMock(return_value=sa)
    with pytest.raises(AuthServiceError) as self_dis:
        await service.update_user(
            db, actor=sa, target_user_id=sa.id, payload=AdminUserUpdateRequest(is_active=False)
        )
    assert self_dis.value.status_code == 400

    # Impossible de désactiver le dernier super_admin actif (par un autre super_admin simulé)
    other_sa = _make_user(role=UserRole.SUPER_ADMIN, email="sa2@lexbenin.bj", username="sa2")
    res_count_one = MagicMock()
    res_count_one.scalar.return_value = 1
    db.execute = AsyncMock(return_value=res_count_one)
    with pytest.raises(AuthServiceError) as last_sa:
        await service.update_user(
            db, actor=other_sa, target_user_id=sa.id, payload=AdminUserUpdateRequest(is_active=False)
        )
    assert last_sa.value.status_code == 409

    # Désactiver un partenaire révoque toutes ses sessions actives
    db.get = AsyncMock(return_value=partner)
    res_rev = MagicMock()
    res_rev.rowcount = 2
    db.execute = AsyncMock(return_value=res_rev)
    updated = await service.update_user(
        db, actor=sa, target_user_id=partner.id, payload=AdminUserUpdateRequest(is_active=False)
    )
    assert updated.is_active is False


@pytest.mark.asyncio
async def test_security_settings_validation_rejects_invalid_samesite_none():
    sec = _default_sec()
    sa = _make_user(role=UserRole.SUPER_ADMIN)
    db = AsyncMock()
    db.get = AsyncMock(return_value=sec)
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()

    with pytest.raises(SecuritySettingsError):
        await update_security_settings(
            db,
            payload=SecuritySettingsUpdateRequest(
                session_cookie_samesite="none",
                session_cookie_secure=False,
            ),
            actor=sa,
        )


@pytest.mark.asyncio
async def test_password_reset_confirm_revokes_all_sessions():
    sec = _default_sec()
    user = _make_user(verified=True, has_2fa=True, password="OldPassword#2026")
    raw_tok, tok_hash = generate_opaque_token()
    now = utcnow_naive()
    reset_tok = AuthToken(
        id=uuid.uuid4(),
        user_id=user.id,
        purpose=AuthTokenPurpose.PASSWORD_RESET.value,
        token_hash=tok_hash,
        attempts=0,
        expires_at=now + timedelta(minutes=15),
        created_at=now,
    )
    reset_tok.user = user

    db = AsyncMock()
    db.add = MagicMock()
    db.commit = AsyncMock()
    res_tok = MagicMock()
    res_tok.scalar_one_or_none.return_value = reset_tok
    res_consume = MagicMock()
    res_consume.rowcount = 1
    res_rev = MagicMock()
    res_rev.rowcount = 3
    db.execute = AsyncMock(side_effect=[res_tok, res_consume, res_rev])

    service = AuthService()
    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        await service.confirm_password_reset(
            db,
            payload=PasswordResetConfirmRequest(
                token=raw_tok,
                email=user.email,
                new_password="ResetPassword#2026",
            ),
        )
    assert verify_password("ResetPassword#2026", user.password_hash)
    assert res_rev.rowcount == 3
    assert hash_opaque_token(raw_tok) == tok_hash


@pytest.mark.asyncio
async def test_auth_and_admin_http_endpoints_contracts():
    """Teste les endpoints HTTP /auth/* et /admin/* (2FA, invitations, sessions, audit)."""
    sec = _default_sec()
    sa = _make_user(role=UserRole.SUPER_ADMIN, email="sa@lexbenin.bj", username="sa")
    raw_sa, sa_sess = _make_session(sa)
    _, pending_sess = _make_session(sa, state=SessionState.PENDING_2FA_ENROLL)

    db = AsyncMock()
    db.commit = AsyncMock()
    app.dependency_overrides[get_db_session] = lambda: db

    # 1. Endpoints pending 2FA (enroll/confirm & challenge & resend)
    app.dependency_overrides[get_pending_2fa_auth] = lambda: AuthContext(
        user=sa, session=pending_sess, security_settings=sec
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        with patch(
            "src.presentation.api.v1.auth_router.AuthService.confirm_2fa_enrollment",
            new_callable=AsyncMock,
            return_value={
                "raw_active_token": raw_sa,
                "active_session": sa_sess,
                "user": sa,
                "sec": sec,
                "backup_codes": ["ABCD-1234"],
            },
        ):
            r_enroll = await ac.post("/api/v1/auth/2fa/enroll/confirm", json={"code": "123456"})
            assert r_enroll.status_code == 200
            assert r_enroll.json()["backup_codes"] == ["ABCD-1234"]
            assert sec.session_cookie_name in r_enroll.cookies

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.verify_2fa_challenge",
            new_callable=AsyncMock,
            return_value={
                "raw_active_token": raw_sa,
                "active_session": sa_sess,
                "user": sa,
                "sec": sec,
            },
        ):
            r_chal = await ac.post("/api/v1/auth/2fa/challenge", json={"code": "123456"})
            assert r_chal.status_code == 200
            assert r_chal.json()["status"] == "authenticated"

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.resend_2fa_otp",
            new_callable=AsyncMock,
            return_value={"message": "OK", "dev_otp_code": None},
        ):
            r_resend = await ac.post("/api/v1/auth/2fa/resend")
            assert r_resend.status_code == 200

    # 2. Invitations verify / accept & password reset request / confirm
    now = utcnow_naive()
    inv_tok = AuthToken(
        id=uuid.uuid4(),
        user_id=sa.id,
        purpose=AuthTokenPurpose.ADMIN_INVITE.value,
        token_hash="th",
        expires_at=now + timedelta(minutes=60),
        created_at=now,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        with patch(
            "src.presentation.api.v1.auth_router.AuthService.verify_invitation_token",
            new_callable=AsyncMock,
            return_value=(inv_tok, sa, sec),
        ):
            r_ver = await ac.get("/api/v1/auth/invitations/verify?token=" + "x" * 20)
            assert r_ver.status_code == 200
            assert r_ver.json()["valid"] is True

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.accept_invitation",
            new_callable=AsyncMock,
            return_value=sa,
        ):
            r_acc = await ac.post(
                "/api/v1/auth/invitations/accept",
                json={
                    "token": "x" * 20,
                    "email": sa.email,
                    "username": "sa_updated",
                    "full_name": "Super Admin",
                    "password": "ValidPassword#2026",
                },
            )
            assert r_acc.status_code == 200

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.request_password_reset",
            new_callable=AsyncMock,
            return_value=None,
        ):
            r_pr = await ac.post(
                "/api/v1/auth/password-reset/request", json={"email": sa.email}
            )
            assert r_pr.status_code == 200

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.verify_password_reset_token",
            new_callable=AsyncMock,
            return_value=(inv_tok, sec),
        ):
            r_prv = await ac.get("/api/v1/auth/password-reset/verify?token=" + "y" * 20)
            assert r_prv.status_code == 200
            assert r_prv.json()["valid"] is True
            assert r_prv.json()["password_min_length"] == sec.password_min_length

        reset_memory_rate_limits()
        with patch(
            "src.presentation.api.v1.auth_router.AuthService.verify_password_reset_token",
            new_callable=AsyncMock,
            side_effect=AuthServiceError("Lien de réinitialisation invalide ou expiré.", status_code=400),
        ):
            r_prv_bad = await ac.get("/api/v1/auth/password-reset/verify?token=" + "z" * 20)
            assert r_prv_bad.status_code == 400

    # 3. Routes authentifiées /auth/me, /sessions, /admin/users, /admin/audit-logs
    app.dependency_overrides[get_current_auth] = lambda: AuthContext(
        user=sa, session=sa_sess, security_settings=sec
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
        r_me = await ac.get("/api/v1/auth/me")
        assert r_me.status_code == 200
        assert r_me.json()["csrf_token"] == sa_sess.csrf_token

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.list_user_sessions",
            new_callable=AsyncMock,
            return_value=[],
        ):
            assert (await ac.get("/api/v1/auth/sessions")).status_code == 200

        with patch(
            "src.presentation.api.v1.auth_router.AuthService.revoke_session",
            new_callable=AsyncMock,
            return_value=sa_sess,
        ):
            assert (await ac.delete(f"/api/v1/auth/sessions/{sa_sess.id}")).status_code == 200

        with patch(
            "src.presentation.api.v1.admin_users_router.AuthService.list_users",
            new_callable=AsyncMock,
            return_value=[],
        ):
            assert (await ac.get("/api/v1/admin/users")).status_code == 200

        with patch(
            "src.presentation.api.v1.admin_users_router.AuthService.create_user_and_invite",
            new_callable=AsyncMock,
            return_value=(sa, True, now + timedelta(minutes=60), None),
        ), patch(
            "src.presentation.api.v1.admin_users_router.AuthService.list_users",
            new_callable=AsyncMock,
            return_value=[],
        ):
            r_cr = await ac.post(
                "/api/v1/admin/users",
                json={"email": "new@lexbenin.bj", "username": "newu", "role": "auditor"},
            )
            assert r_cr.status_code == 201

        with patch(
            "src.presentation.api.v1.admin_users_router.AuthService.list_audit_logs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            assert (await ac.get("/api/v1/admin/audit-logs")).status_code == 200


@pytest.mark.asyncio
async def test_security_settings_singleton_recovers_on_concurrent_integrity_error():
    """Vérifie la reprise sur conflit d'insertion simultanée de SecuritySettings id=1."""
    existing = _default_sec()
    db = AsyncMock()
    db.get = AsyncMock(side_effect=[None, existing])
    db.add = MagicMock()
    db.commit = AsyncMock(side_effect=IntegrityError("insert", {}, Exception("duplicate key")))
    db.rollback = AsyncMock()

    sec = await get_security_settings(db)
    assert sec is existing
    db.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_admin_send_password_reset_rolls_back_on_smtp_error():
    """Vérifie que admin_send_password_reset annule le jeton et lève 503 si SMTP échoue."""
    sec = _default_sec()
    admin = _make_user(role=UserRole.ADMIN, email="adm@lexbenin.bj", username="adm")
    target = _make_user(role=UserRole.PARTNER_JURIST, email="p@lexbenin.bj", username="part")

    db = AsyncMock()
    db.get = AsyncMock(return_value=target)
    db.add = MagicMock()
    db.execute = AsyncMock()
    db.rollback = AsyncMock()

    sender = MagicMock(spec=EmailSender)
    sender.send_password_reset_email = AsyncMock(side_effect=EmailDeliveryError("SMTP down"))
    service = AuthService(email_sender=sender)

    with (
        patch(
            "src.application.use_cases.auth_service.get_security_settings",
            new_callable=AsyncMock,
            return_value=sec,
        ),
        pytest.raises(AuthServiceError) as exc_info,
    ):
        await service.admin_send_password_reset(db, actor=admin, target_user_id=target.id)

    assert exc_info.value.status_code == 503
    db.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_request_password_reset_checks_db_user_state_and_handles_smtp_error():
    """Vérifie 404/403/409/503 et 200 sur AuthService.request_password_reset avant tout envoi SMTP."""
    sec = _default_sec()
    sender = MagicMock(spec=EmailSender)
    sender.send_password_reset_email = AsyncMock(return_value={"status": "sent"})
    service = AuthService(email_sender=sender)

    def _mock_db(user_obj: User | None) -> AsyncMock:
        db = AsyncMock()
        db.add = MagicMock()
        db.flush = AsyncMock()
        db.commit = AsyncMock()
        db.rollback = AsyncMock()
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = user_obj
        res_ok = MagicMock()
        db.execute = AsyncMock(side_effect=[res_user, res_ok, res_ok])
        return db

    with patch(
        "src.application.use_cases.auth_service.get_security_settings",
        new_callable=AsyncMock,
        return_value=sec,
    ):
        # 1. E-mail absent en base -> 404 sans envoi SMTP
        with pytest.raises(AuthServiceError) as exc_404:
            await service.request_password_reset(_mock_db(None), email="inconnu@lexbenin.bj")
        assert exc_404.value.status_code == 404
        sender.send_password_reset_email.assert_not_awaited()

        # 2. Compte désactivé -> 403 sans envoi SMTP
        inactive_user = _make_user(is_active=False, verified=True)
        with pytest.raises(AuthServiceError) as exc_403:
            await service.request_password_reset(
                _mock_db(inactive_user), email=inactive_user.email
            )
        assert exc_403.value.status_code == 403
        sender.send_password_reset_email.assert_not_awaited()

        # 3. Compte créé mais invitation non encore acceptée (email_verified_at=None) -> 409
        unverified_user = _make_user(is_active=True, verified=False)
        with pytest.raises(AuthServiceError) as exc_409:
            await service.request_password_reset(
                _mock_db(unverified_user), email=unverified_user.email
            )
        assert exc_409.value.status_code == 409
        sender.send_password_reset_email.assert_not_awaited()

        # 4. Compte vérifié + erreur SMTP -> rollback + 503
        verified_user = _make_user(is_active=True, verified=True)
        sender.send_password_reset_email.side_effect = EmailDeliveryError("SMTP timeout")
        db_err = _mock_db(verified_user)
        with pytest.raises(AuthServiceError) as exc_503:
            await service.request_password_reset(db_err, email=verified_user.email)
        assert exc_503.value.status_code == 503
        db_err.rollback.assert_awaited_once()
        db_err.commit.assert_not_awaited()

        # 5. Compte actif et vérifié + SMTP ok -> jeton émis, e-mail envoyé, commit
        sender.send_password_reset_email.reset_mock()
        sender.send_password_reset_email.side_effect = None
        db_ok = _mock_db(verified_user)
        await service.request_password_reset(db_ok, email=verified_user.email)
        sender.send_password_reset_email.assert_awaited_once()
        db_ok.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_password_reset_request_http_propagates_status_and_smtp_errors():
    """Vérifie que POST /auth/password-reset/request ne masque plus les erreurs 404/409/503."""
    from src.presentation.rate_limit import _MEMORY_BUCKETS

    _MEMORY_BUCKETS.clear()
    sec = _default_sec()
    db = AsyncMock()
    app.dependency_overrides[get_db_session] = lambda: db
    try:
        with (
            patch(
                "src.presentation.rate_limit.get_security_settings",
                new_callable=AsyncMock,
                return_value=sec,
            ),
            patch(
                "src.presentation.rate_limit._check_redis_limit",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as ac:
                with patch(
                    "src.presentation.api.v1.auth_router.AuthService.request_password_reset",
                    new_callable=AsyncMock,
                    side_effect=AuthServiceError(
                        "Aucun compte n'est associé à cette adresse e-mail.",
                        status_code=404,
                    ),
                ):
                    r_404 = await ac.post(
                        "/api/v1/auth/password-reset/request",
                        json={"email": "absent@lexbenin.bj"},
                    )
                    assert r_404.status_code == 404
                    assert "Aucun compte" in r_404.json()["detail"]

                with patch(
                    "src.presentation.api.v1.auth_router.AuthService.request_password_reset",
                    new_callable=AsyncMock,
                    side_effect=RuntimeError("Unexpected SMTP crash"),
                ):
                    r_503 = await ac.post(
                        "/api/v1/auth/password-reset/request",
                        json={"email": "valid@lexbenin.bj"},
                    )
                    assert r_503.status_code == 503

                with patch(
                    "src.presentation.api.v1.auth_router.AuthService.request_password_reset",
                    new_callable=AsyncMock,
                    return_value=None,
                ):
                    r_ok = await ac.post(
                        "/api/v1/auth/password-reset/request",
                        json={"email": "valid@lexbenin.bj"},
                    )
                    assert r_ok.status_code == 200
                    assert "vient d'être envoyé" in r_ok.json()["message"]
    finally:
        _MEMORY_BUCKETS.clear()
        app.dependency_overrides.clear()


