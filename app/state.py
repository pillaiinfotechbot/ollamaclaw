"""Shared application state — avoids circular imports."""
from redis.asyncio import Redis

redis_client: Redis | None = None
