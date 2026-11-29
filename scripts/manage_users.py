#!/usr/bin/env python3
"""Script CLI d'amorçage et d'administration des comptes LEXBENIN (zéro mot de passe connu).

Usage :
    python scripts/manage_users.py bootstrap --email admin@lexbenin.bj --username superadmin
    python scripts/manage_users.py resend-invite --email admin@lexbenin.bj
    python scripts/manage_users.py list-users
    python scripts/manage_users.py disable-user --email user@lexbenin.bj
"""

import argparse
import asyncio
import sys
from pathlib import Path

from sqlalchemy import func, select

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.application.use_cases.auth_service import AuthService, AuthServiceError  # noqa: E402
from src.core.database import AsyncSessionLocal  # noqa: E402
from src.core.security import utcnow_naive  # noqa: E402
from src.domain.entities.user import User  # noqa: E402


async def _run_bootstrap(email: str, username: str, force: bool) -> int:
    service = AuthService()
    async with AsyncSessionLocal() as session:
        try:
            user, invite_url, sent = await service.bootstrap_super_admin(
                session,
                email=email,
                username=username,
                force=force,
            )
        except AuthServiceError as exc:
            print(f"❌ Erreur : {exc.detail}", file=sys.stderr)
            return 1

    print(f"✅ Compte super_admin initialisé : {user.email} (username={user.username})")
    if sent:
        print("📧 Lien d'activation unique envoyé par e-mail (valable selon admin_invite_ttl_minutes).")
    else:
        print("⚠️ SMTP non configuré : voici le lien d'activation unique (affiché une seule fois) :")
        print(f"   {invite_url}")
    return 0


async def _run_resend_invite(email: str) -> int:
    service = AuthService()
    async with AsyncSessionLocal() as session:
        user = (
            await session.execute(select(User).where(func.lower(User.email) == email.strip().lower()))
        ).scalar_one_or_none()
        if user is None:
            print("❌ Utilisateur introuvable.", file=sys.stderr)
            return 1
        try:
            _, sent, _, dev_url = await service.resend_user_invite(
                session,
                actor=user,
                target_user_id=user.id,
            )
        except AuthServiceError as exc:
            print(f"❌ Erreur : {exc.detail}", file=sys.stderr)
            return 1
    if sent:
        print(f"📧 Nouvelle invitation envoyée à {user.email}.")
    else:
        print(f"⚠️ SMTP non configuré. Lien d'activation : {dev_url}")
    return 0


async def _run_list_users() -> int:
    service = AuthService()
    async with AsyncSessionLocal() as session:
        users = await service.list_users(session)
    if not users:
        print("Aucun compte enregistré.")
        return 0
    for u in users:
        verified = "vérifié" if u.email_verified_at else "en attente"
        tfa = "2FA OK" if u.two_factor_confirmed_at else "2FA non enrôlée"
        state = "actif" if u.is_active else "désactivé"
        print(f"- {u.username} <{u.email}> | role={u.role} | {state} | {verified} | {tfa} | sessions={u.active_sessions_count}")
    return 0


async def _run_disable_user(email: str) -> int:
    service = AuthService()
    async with AsyncSessionLocal() as session:
        user = (
            await session.execute(select(User).where(func.lower(User.email) == email.strip().lower()))
        ).scalar_one_or_none()
        if user is None:
            print("❌ Utilisateur introuvable.", file=sys.stderr)
            return 1
        user.is_active = False
        user.updated_at = utcnow_naive()
        revoked = await service.revoke_all_user_sessions(
            session, user_id=user.id, reason="disabled_via_cli"
        )
        await service.record_audit(
            session,
            event_type="user_updated",
            target_user_id=user.id,
            details={"is_active": False, "source": "cli", "revoked_sessions": revoked},
        )
        await session.commit()
    print(f"✅ Compte {email} désactivé ({revoked} session(s) révoquée(s)).")
    return 0


def main() -> None:
    """Point d'entrée CLI d'administration des comptes LEXBENIN."""
    parser = argparse.ArgumentParser(description="Gestion CLI des comptes LEXBENIN.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Initialise le tout premier super_admin sans mot de passe connu.")
    p_boot.add_argument("--email", required=True, help="Adresse e-mail cible du super_admin.")
    p_boot.add_argument("--username", required=True, help="Nom d'utilisateur unique.")
    p_boot.add_argument("--force", action="store_true", help="Autorise l'exécution même si un super_admin vérifié existe.")

    p_resend = sub.add_parser("resend-invite", help="Régénère une invitation d'activation.")
    p_resend.add_argument("--email", required=True)

    sub.add_parser("list-users", help="Liste les comptes utilisateurs.")

    p_disable = sub.add_parser("disable-user", help="Désactive un compte et révoque ses sessions.")
    p_disable.add_argument("--email", required=True)

    args = parser.parse_args()
    if args.command == "bootstrap":
        code = asyncio.run(_run_bootstrap(args.email, args.username, args.force))
    elif args.command == "resend-invite":
        code = asyncio.run(_run_resend_invite(args.email))
    elif args.command == "list-users":
        code = asyncio.run(_run_list_users())
    else:
        code = asyncio.run(_run_disable_user(args.email))
    sys.exit(code)


if __name__ == "__main__":
    main()
