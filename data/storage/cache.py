"""Redis cache. A cache failure is logged and treated as a miss, never raised."""

import json
import logging
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote

import redis.asyncio as redis

logger = logging.getLogger(__name__)


class CacheManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.redis_client: Optional[redis.Redis] = None
        self.is_connected = False

    def _url(self) -> str:
        url = self.config.get('REDIS_URL')
        if url:
            return url
        password = self.config.get('REDIS_PASSWORD')
        auth = f":{quote(password, safe='')}@" if password else ''
        return (f"redis://{auth}{self.config.get('REDIS_HOST', 'redis')}:"
                f"{self.config.get('REDIS_PORT', 6379)}/{self.config.get('REDIS_DB', 0)}")

    async def connect(self) -> None:
        self.redis_client = redis.from_url(
            self._url(), decode_responses=False, socket_keepalive=True,
            socket_connect_timeout=5, socket_timeout=5,
            max_connections=int(self.config.get('REDIS_MAX_CONNECTIONS', 20)),
            health_check_interval=30,
        )
        try:
            await self.redis_client.ping()
        except Exception:
            await self.redis_client.aclose()
            self.redis_client = None
            raise
        self.is_connected = True
        logger.info("Connected to Redis")

    async def disconnect(self) -> None:
        client, self.redis_client = self.redis_client, None
        self.is_connected = False
        if client is not None:
            await client.aclose()

    async def get(self, key: str) -> Optional[Any]:
        if self.redis_client is None:
            return None
        try:
            value = await self.redis_client.get(key)
        except (redis.RedisError, OSError) as e:
            logger.warning("Cache get failed for %s: %s", key, type(e).__name__)
            return None
        if value is None:
            return None
        try:
            return json.loads(value)
        except ValueError:
            return value.decode('utf-8', 'replace')

    async def set(self, key: str, value: Any, ttl: int = 300) -> None:
        """Store `value` as JSON; types JSON does not know become strings."""
        if self.redis_client is None:
            return
        try:
            data = json.dumps(value, default=str)
            await self.redis_client.set(key, data, ex=ttl if ttl > 0 else None)
        except (redis.RedisError, OSError, TypeError) as e:
            logger.warning("Cache set failed for %s: %s", key, type(e).__name__)

    async def delete(self, key: Union[str, List[str]]) -> int:
        keys = [key] if isinstance(key, str) else key
        if self.redis_client is None or not keys:
            return 0
        try:
            return await self.redis_client.delete(*keys)
        except (redis.RedisError, OSError) as e:
            logger.warning("Cache delete failed: %s", type(e).__name__)
            return 0

    async def clear(self, pattern: str) -> int:
        """Delete keys matching a glob pattern. Returns how many."""
        if self.redis_client is None:
            return 0
        try:
            return await self.delete([k async for k in self.redis_client.scan_iter(match=pattern)])
        except (redis.RedisError, OSError) as e:
            logger.warning("Cache clear failed: %s", type(e).__name__)
            return 0
