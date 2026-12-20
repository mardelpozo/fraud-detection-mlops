"""Access control: "only those eyes which are meant to see the data and use the
system have access to it" (task sheet step 5).

- Role-based API keys sent in the `X-API-Key` header.
  caseworker -> score applications · auditor -> read model + monitoring info ·
  admin -> everything, incl. hot-reloading a new model.
- Keys are never stored in clear text: the service only knows their SHA-256
  hashes, injected through the FRAUD_API_KEYS environment variable (a GitHub
  Actions secret / Docker secret in deployment), e.g.
      FRAUD_API_KEYS="caseworker:<sha256>,admin:<sha256>"
- Comparison is constant-time (hmac.compare_digest) to avoid timing leaks.
- Applicant identifiers are pseudonymised with a keyed hash (HMAC-SHA256,
  FRAUD_PSEUDONYM_KEY) before they reach the prediction log, so monitoring data
  carries no direct identifier (GDPR Art. 4(5) pseudonymisation).
In a real agency the keys would be replaced by the agency's identity provider
(OIDC/OAuth2 tokens with the same roles); the role model stays the same.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

ROLE_PERMISSIONS = {
    "caseworker": {"predict"},
    "auditor": {"read"},
    "admin": {"predict", "read", "admin"},
}

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _load_keys() -> list[tuple[str, str]]:
    raw = os.environ.get("FRAUD_API_KEYS", "")
    out = []
    for item in filter(None, (x.strip() for x in raw.split(","))):
        role, _, digest = item.partition(":")
        if role in ROLE_PERMISSIONS and len(digest) == 64:
            out.append((role, digest.lower()))
    return out


def role_for(key: str | None) -> str | None:
    if not key:
        return None
    digest = hash_key(key)
    match = None
    for role, d in _load_keys():
        if hmac.compare_digest(digest, d):
            match = role
    return match


def require(permission: str):
    def checker(key: str | None = Security(_header)) -> str:
        role = role_for(key)
        if role is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key")
        if permission not in ROLE_PERMISSIONS[role]:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{role}' may not '{permission}'")
        return role

    return Depends(checker)


def pseudonymise(identifier: str) -> str:
    key = os.environ.get("FRAUD_PSEUDONYM_KEY", "dev-only-not-secret").encode()
    return hmac.new(key, identifier.encode(), hashlib.sha256).hexdigest()[:16]


def new_key() -> tuple[str, str]:
    """Return (plain key, sha256) - plain key goes to the user once, hash to the service."""
    k = secrets.token_urlsafe(32)
    return k, hash_key(k)


if __name__ == "__main__":
    import sys

    role = sys.argv[1] if len(sys.argv) > 1 else "caseworker"
    k, h = new_key()
    print(f"API key for {role} (give to the user, store nowhere else): {k}")
    print(f"Add to FRAUD_API_KEYS: {role}:{h}")
