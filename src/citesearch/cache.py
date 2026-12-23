"""Thin wrapper over a Valkey/Redis-protocol client, shared by the answer
cache and the graph caches, so this stays a plain module, not a Strategy/Factory pair."""

import hashlib
import json
import logging

import redis

from citesearch.config import Settings

logger = logging.getLogger(__name__)

GRAPH_CACHE_TTL_SECONDS = 30 * 24 * 3600


def get_cache_client(settings: Settings) -> redis.Redis:
    return redis.Redis.from_url(settings.cache_url)


def make_cache_key(*parts: object) -> str:
    """Content-addressed key: encoding the corpus chunk count as one of
    `parts` means a new ingest produces a new key automatically, instead
    of needing explicit cache-invalidation code."""
    canonical = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def cache_get(client, key: str) -> bytes | None:
    """Caching is an optimization, not a hard dependency -- same reasoning
    the pipeline already applies to query rewrite (falls back on failure
    rather than taking the whole request down with it)."""
    try:
        return client.get(key)
    except redis.RedisError:
        logger.warning("Cache read failed; treating as a miss.", exc_info=True)
        return None


ANSWER_REGISTRY = "answers:"


def cache_set(client, key: str, value: bytes, ttl_seconds: int, answer_version: str | None = None) -> None:
    """answer_version marks the key as an answer cache entry written under that index version, so a purge can find it: the key is a hash."""
    try:
        if answer_version:  # registered first: a value that is written is always one a flush can find
            registry = f"{ANSWER_REGISTRY}{answer_version}"
            client.sadd(registry, key)
            client.expire(registry, ttl_seconds)
        client.set(key, value, ex=ttl_seconds)
    except redis.RedisError:
        logger.warning("Cache write failed; continuing without caching this result.", exc_info=True)


def count_answer_entries(client) -> int:
    """Answer cache entries of every index version. Raises redis.RedisError: a purge must know."""
    return sum(client.scard(registry) for registry in client.scan_iter(match=ANSWER_REGISTRY + "*"))


def flush_answer_entries(client) -> int:
    """Deletes every answer cache entry, whatever its index version, and the registries. Cached answers hold quoted text, and a key is a hash, so none can be picked out by document. Raises redis.RedisError."""
    flushed = 0
    for registry in list(client.scan_iter(match=ANSWER_REGISTRY + "*")):
        keys = list(client.smembers(registry))
        flushed += len(keys)
        if keys:
            client.delete(*keys)
        client.delete(registry)
    return flushed
