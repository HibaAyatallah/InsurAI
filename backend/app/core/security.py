"""Small dependency-free password and bearer-token helpers.

Production deployments must set AUTH_SECRET. When omitted in development, the
process gets a random ephemeral secret and all issued tokens expire at restart.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models import User

_DEV_SECRET = secrets.token_bytes(32)
_BEARER = HTTPBearer(auto_error=False)
_SCRYPT_N = 2**14


def _secret() -> bytes:
    if settings.auth_secret:
        return settings.auth_secret.encode("utf-8")
    if settings.environment.lower() in {"prod", "production"}:
        raise HTTPException(status_code=503, detail="AUTH_SECRET doit être configuré en production")
    return _DEV_SECRET


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=8, p=1, dklen=64)
    return f"scrypt${_SCRYPT_N}${base64.urlsafe_b64encode(salt).decode()}${base64.urlsafe_b64encode(digest).decode()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, n_value, salt_value, digest_value = encoded.split("$", 3)
        if scheme != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_value.encode())
        expected = base64.urlsafe_b64decode(digest_value.encode())
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n_value), r=8, p=1, dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def create_access_token(user_id: int) -> tuple[str, int]:
    expires_in = max(5, settings.access_token_expire_minutes) * 60
    payload = f"{user_id}:{int(time.time()) + expires_in}".encode()
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    signature = hmac.new(_secret(), encoded.encode(), hashlib.sha256).digest()
    token = encoded + "." + base64.urlsafe_b64encode(signature).decode().rstrip("=")
    return token, expires_in


def decode_access_token(token: str) -> int:
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(_secret(), encoded.encode(), hashlib.sha256).digest()
        supplied = base64.urlsafe_b64decode((signature + "=" * (-len(signature) % 4)).encode())
        if not hmac.compare_digest(expected, supplied):
            raise ValueError("signature")
        payload = base64.urlsafe_b64decode((encoded + "=" * (-len(encoded) % 4)).encode()).decode()
        user_value, expiry_value = payload.split(":", 1)
        if int(expiry_value) <= int(time.time()):
            raise ValueError("expired")
        return int(user_value)
    except (ValueError, UnicodeDecodeError, TypeError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Jeton invalide ou expiré", headers={"WWW-Authenticate": "Bearer"}) from None


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Authentification requise", headers={"WWW-Authenticate": "Bearer"})
    user_id = decode_access_token(credentials.credentials)
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="Compte inactif ou introuvable", headers={"WWW-Authenticate": "Bearer"})
    return user
