"""Utilitaires cryptographiques transverses (mots de passe, jetons, OTP, HMAC)."""

import base64
import hashlib
import hmac
import secrets
from datetime import UTC, datetime

import bcrypt

from src.core.config import get_settings

# Pré-hachage constant utilisé lorsque le compte demandé est inexistant
# (évite les attaques temporelles par énumération d'utilisateurs).
_DUMMY_PASSWORD_HASH: str | None = None


def utcnow_naive() -> datetime:
    """Retourne l'instant UTC courant sans tzinfo (compatible colonnes DateTime PostgreSQL)."""
    return datetime.now(UTC).replace(tzinfo=None)


def _prepare_bcrypt_secret(raw_secret: str) -> bytes:
    """Pré-hache en SHA-256 + base64 (44 octets) pour éviter la troncature à 72 octets de bcrypt."""
    digest = hashlib.sha256(raw_secret.encode("utf-8")).digest()
    return base64.b64encode(digest)


def hash_password(password: str, rounds: int = 12) -> str:
    """Hache un mot de passe (ou un code de secours) avec bcrypt."""
    prepared = _prepare_bcrypt_secret(password)
    hashed = bcrypt.hashpw(prepared, bcrypt.gensalt(rounds=rounds))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Vérifie en temps constant un mot de passe face à son empreinte bcrypt."""
    if not plain_password or not password_hash:
        return False
    try:
        prepared = _prepare_bcrypt_secret(plain_password)
        return bcrypt.checkpw(prepared, password_hash.encode("utf-8"))
    except ValueError:
        return False


def dummy_verify_password(plain_password: str) -> None:
    """Exécute une vérification bcrypt factice afin d'égaliser les temps de réponse."""
    global _DUMMY_PASSWORD_HASH
    if _DUMMY_PASSWORD_HASH is None:
        _DUMMY_PASSWORD_HASH = hash_password("lexbenin-dummy-constant-time-guard", rounds=12)
    verify_password(plain_password, _DUMMY_PASSWORD_HASH)


def generate_csprng_password() -> str:
    """Génère un mot de passe aléatoire cryptographique inconnu (32 octets)."""
    return secrets.token_bytes(32).hex()


def hash_opaque_token(raw_token: str) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'un jeton opaque ou OTP."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_opaque_token() -> tuple[str, str]:
    """Génère un jeton URL-safe (32 octets) et son empreinte SHA-256 pour stockage en base."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_opaque_token(raw)


def generate_otp_code(digits: int = 6) -> str:
    """Génère un code OTP numérique cryptographiquement aléatoire."""
    upper = 10**digits
    return f"{secrets.randbelow(upper):0{digits}d}"


def generate_backup_codes(count: int = 8) -> list[str]:
    """Génère une liste de codes de secours lisibles au format XXXX-XXXX."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    codes: list[str] = []
    for _ in range(count):
        left = "".join(secrets.choice(alphabet) for _ in range(4))
        right = "".join(secrets.choice(alphabet) for _ in range(4))
        codes.append(f"{left}-{right}")
    return codes


def generate_csrf_token() -> str:
    """Génère un jeton CSRF aléatoire lié à une session."""
    return secrets.token_urlsafe(24)


def safe_equal(left: str, right: str) -> bool:
    """Comparaison en temps constant de deux chaînes UTF-8."""
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def pseudonymize_identifier(raw_id: str | None) -> str:
    """Pseudonymise un identifiant citoyen (RG-JUR8) via HMAC-SHA256 salé par SECRET_KEY."""
    if not raw_id:
        return "anonymous"
    secret = get_settings().SECRET_KEY.encode("utf-8")
    return hmac.new(secret, raw_id.encode("utf-8"), hashlib.sha256).hexdigest()


def sign_interaction_token(interaction_id: str, user_hash: str) -> str:
    """Signe un jeton d'appartenance pour protéger /feedback et /escalate."""
    secret = get_settings().SECRET_KEY.encode("utf-8")
    msg = f"{interaction_id}:{user_hash}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def verify_interaction_token(interaction_id: str, user_hash: str, token: str | None) -> bool:
    """Vérifie en temps constant le jeton HMAC associé à une interaction."""
    if not token:
        return False
    expected = sign_interaction_token(interaction_id, user_hash)
    return safe_equal(token, expected)
