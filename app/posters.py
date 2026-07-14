from __future__ import annotations

import re
from typing import Any

import requests

IMDB_ID_RE = re.compile(r"(tt\d+)")


def _extract_imdb_id(source: str | None) -> str | None:
    if not source:
        return None
    match = IMDB_ID_RE.search(source)
    return match.group(1) if match else None


def _is_placeholder(url: str | None) -> bool:
    if not url:
        return True
    return "placehold.co" in url


class OMDbPosterResolver:
    def __init__(self, base_url: str, api_key: str, timeout_seconds: int = 8) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    def _query(self, params: dict[str, str]) -> str | None:
        try:
            resp = self.session.get(
                self.base_url,
                params={"apikey": self.api_key, **params},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
            poster = payload.get("Poster")
            if payload.get("Response") == "True" and poster and poster != "N/A":
                return poster
            return None
        except requests.RequestException:
            return None

    def resolve(self, item: dict[str, Any]) -> str | None:
        imdb_id = _extract_imdb_id(item.get("source"))
        if imdb_id:
            poster = self._query({"i": imdb_id})
            if poster:
                return poster
        media_type = "series" if item.get("content_type") == "series" else "movie"
        return self._query(
            {
                "t": str(item.get("title", "")),
                "y": str(item.get("release_year", "")),
                "type": media_type,
            }
        )

    def enrich_catalog(self, catalog: list[dict[str, Any]]) -> int:
        updated = 0
        for item in catalog:
            if not _is_placeholder(item.get("thumbnail")):
                continue
            poster = self.resolve(item)
            if poster:
                item["thumbnail"] = poster
                updated += 1
        return updated

