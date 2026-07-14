import time

from app.cache import TTLCache


def test_ttl_cache_expiration() -> None:
    cache: TTLCache[int] = TTLCache(ttl_seconds=1)
    cache.set("x", 123)
    assert cache.get("x") == 123
    time.sleep(1.1)
    assert cache.get("x") is None

