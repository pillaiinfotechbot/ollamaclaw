"""
Health check and API key management routes.
"""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import generate_api_key, require_auth
from app.db import ApiKey, get_session

router = APIRouter()

VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class CreateKeyRequest(BaseModel):
    name: str


class KeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    created_at: datetime
    last_used_at: datetime | None = None
    is_active: bool


class CreateKeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    key: str          # raw key — shown ONCE
    created_at: datetime


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health", tags=["System"])
async def health(session: AsyncSession = Depends(get_session)):
    """Public health check — no auth required."""
    db_status = "ok"
    redis_status = "ok"

    # DB check
    try:
        await session.execute(text("SELECT 1"))
    except Exception:
        db_status = "error"

    # Redis check
    try:
        from app.main import redis_client  # imported lazily to avoid circular refs
        await redis_client.ping()
    except Exception:
        redis_status = "error"

    return {
        "status": "ok",
        "redis": redis_status,
        "db": db_status,
        "version": VERSION,
    }


# ---------------------------------------------------------------------------
# API key management
# ---------------------------------------------------------------------------

@router.post("/auth/keys", response_model=CreateKeyResponse, tags=["System"])
async def create_key(
    body: CreateKeyRequest,
    session: AsyncSession = Depends(get_session),
):
    """Create a new API key (no auth required — first-run bootstrap)."""
    raw_key = await generate_api_key(body.name, session)

    result = await session.execute(
        select(ApiKey).where(ApiKey.name == body.name).order_by(ApiKey.created_at.desc())
    )
    api_key = result.scalars().first()

    return CreateKeyResponse(
        id=api_key.id,
        name=api_key.name,
        key=raw_key,
        created_at=api_key.created_at,
    )


@router.get("/auth/keys", response_model=list[KeyResponse], tags=["System"])
async def list_keys(
    _: ApiKey = Depends(require_auth),
    session: AsyncSession = Depends(get_session),
):
    """List all active API keys (auth required). Never returns key_hash or raw key."""
    result = await session.execute(
        select(ApiKey).where(ApiKey.is_active == True)  # noqa: E712
    )
    rows = result.scalars().all()
    return [
        KeyResponse(
            id=k.id,
            name=k.name,
            created_at=k.created_at,
            last_used_at=k.last_used_at,
            is_active=k.is_active,
        )
        for k in rows
    ]


@router.delete("/auth/keys/{key_id}", tags=["System"])
async def delete_key(
    key_id: str,
    _: ApiKey = Depends(require_auth),
    session: AsyncSession = Depends(get_session),
):
    """Deactivate an API key (auth required)."""
    result = await session.execute(select(ApiKey).where(ApiKey.id == key_id))
    api_key = result.scalars().first()

    if api_key is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Key not found")

    api_key.is_active = False
    await session.commit()

    return {"status": "revoked"}
