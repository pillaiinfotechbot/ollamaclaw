"""
API key management — bcrypt hashing, Bearer token middleware.
"""
import secrets
from datetime import datetime, timezone

import bcrypt
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import ApiKey, get_session

PREFIX = "olc_"

_bearer_scheme = HTTPBearer(auto_error=False)


async def generate_api_key(name: str, session: AsyncSession) -> str:
    """
    Generate a new API key.
    - Creates olc_ + 32 random hex chars
    - Stores bcrypt hash in ApiKey table
    - Returns the raw key (caller must show once and discard)
    """
    raw_key = f"{PREFIX}{secrets.token_hex(32)}"
    key_hash = bcrypt.hashpw(raw_key.encode(), bcrypt.gensalt()).decode()

    api_key = ApiKey(name=name, key_hash=key_hash)
    session.add(api_key)
    await session.commit()
    await session.refresh(api_key)

    return raw_key


async def verify_api_key(raw_key: str, session: AsyncSession) -> ApiKey | None:
    """
    Verify a raw key against stored hashes.
    - Finds all active ApiKey records
    - bcrypt.checkpw against each hash
    - Updates last_used_at on match
    - Returns ApiKey or None
    """
    result = await session.execute(
        select(ApiKey).where(ApiKey.is_active == True)  # noqa: E712
    )
    rows = result.scalars().all()

    for api_key in rows:
        try:
            match = bcrypt.checkpw(raw_key.encode(), api_key.key_hash.encode())
        except Exception:
            continue

        if match:
            api_key.last_used_at = datetime.now(timezone.utc)
            await session.commit()
            return api_key

    return None


security = HTTPBearer()


async def require_auth(
    credentials: HTTPAuthorizationCredentials = Security(security),
    session: AsyncSession = Depends(get_session),
) -> ApiKey:
    """
    FastAPI dependency — validates Bearer token.
    Raises HTTP 401 if missing or invalid.
    """
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    api_key = await verify_api_key(credentials.credentials, session)
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return api_key
