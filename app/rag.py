from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from pgvector.psycopg import Vector

from app.cache import TTLCache
from app.chunking import chunk_text
from app.config import Settings, get_settings
from app.database import get_connection
from app.embeddings import MODEL_BY_DOMAIN, get_embedding_model, get_reranker, normalize_batch
from app.llm import generate_with_context
from app.monitoring import QueryMetrics, RAGMonitor


@dataclass(slots=True)
class Candidate:
    item_id: int
    title: str
    content_type: str
    release_year: int
    genres: list[str]
    thumbnail_url: str | None
    synopsis: str
    chunk_text: str
    retrieval_score: float
    rerank_score: float = 0.0


class RAGPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        model_name = self.settings.embedding_model or MODEL_BY_DOMAIN.get(
            self.settings.rag_domain, MODEL_BY_DOMAIN["entertainment"]
        )
        self.embedder = get_embedding_model(
            model_name=model_name,
            expected_dim=384,
            token=self.settings.huggingface_token,
            disable_xet=self.settings.huggingface_disable_xet,
        )
        self.reranker = get_reranker(
            model_name=self.settings.rerank_model,
            token=self.settings.huggingface_token,
            disable_xet=self.settings.huggingface_disable_xet,
        )
        self.cache = TTLCache[list[Candidate]](ttl_seconds=self.settings.cache_ttl_seconds)
        self.monitor = RAGMonitor()

    @staticmethod
    def _normalize_content_type(raw_value: Any) -> str:
        value = str(raw_value or "").strip().lower()
        mapping = {
            "movie": "movie",
            "filme": "movie",
            "filmes": "movie",
            "film": "movie",
            "series": "series",
            "serie": "series",
            "série": "series",
            "series tv": "series",
            "tv series": "series",
            "tv": "series",
            "show": "series",
        }
        normalized = mapping.get(value)
        if normalized:
            return normalized
        raise ValueError(
            f"content_type inválido: '{raw_value}'. Use movie/series "
            f"(também aceito: filme/série)."
        )

    @staticmethod
    def _build_document(item: dict[str, Any]) -> str:
        normalized_content_type = RAGPipeline._normalize_content_type(item.get("content_type"))
        parts = [
            f"Titulo: {item['title']}",
            f"Tipo: {normalized_content_type}",
            f"Ano: {item['release_year']}",
            f"Generos: {', '.join(item['genres'])}",
            f"Sinopse: {item['synopsis']}",
            f"Elenco: {', '.join(item.get('cast', []))}",
        ]
        if item.get("director"):
            parts.append(f"Direcao: {item['director']}")
        return "\n".join(parts)

    def index_catalog(self, catalog: list[dict[str, Any]]) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                indexed_chunks = 0
                for item in catalog:
                    content_type = self._normalize_content_type(item.get("content_type"))
                    cur.execute(
                        """
                        INSERT INTO movies_series (
                          title, content_type, release_year, genres, synopsis, cast_members,
                          director, country, language, imdb_rating, thumbnail_url, source
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (title, content_type, release_year)
                        DO UPDATE SET
                          genres = EXCLUDED.genres,
                          synopsis = EXCLUDED.synopsis,
                          cast_members = EXCLUDED.cast_members,
                          director = EXCLUDED.director,
                          country = EXCLUDED.country,
                          language = EXCLUDED.language,
                          imdb_rating = EXCLUDED.imdb_rating,
                          thumbnail_url = EXCLUDED.thumbnail_url,
                          source = EXCLUDED.source,
                          updated_at = NOW()
                        RETURNING id
                        """,
                        (
                            item["title"],
                            content_type,
                            item["release_year"],
                            item["genres"],
                            item["synopsis"],
                            item.get("cast", []),
                            item.get("director"),
                            item.get("country"),
                            item.get("language"),
                            item.get("imdb_rating"),
                            item.get("thumbnail"),
                            item.get("source"),
                        ),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise RuntimeError("Falha ao persistir item no catálogo: id não retornado pelo banco.")
                    item_id = row[0]
                    cur.execute("DELETE FROM document_chunks WHERE item_id = %s", (item_id,))

                    chunks = chunk_text(
                        self._build_document(item),
                        chunk_size=self.settings.chunk_size,
                        overlap=self.settings.chunk_overlap,
                    )
                    embeddings = self.embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
                    embeddings = normalize_batch(embeddings)

                    for chunk_index, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                        metadata = {
                            "title": item["title"],
                            "content_type": content_type,
                            "release_year": item["release_year"],
                            "genres": item["genres"],
                        }
                        cur.execute(
                            """
                            INSERT INTO document_chunks (
                              item_id, chunk_index, chunk_text, chunk_tokens, metadata, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s)
                            """,
                            (
                                item_id,
                                chunk_index,
                                chunk,
                                len(chunk.split()),
                                json.dumps(metadata),
                                emb.tolist(),
                            ),
                        )
                        indexed_chunks += 1
            conn.commit()
        return indexed_chunks

    def _retrieve(self, query: str, top_k: int) -> tuple[list[Candidate], bool]:
        cache_key = f"{query.strip().lower()}::{top_k}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, True

        query_embedding = self.embedder.encode([query], convert_to_numpy=True, show_progress_bar=False)
        query_embedding = normalize_batch(query_embedding)[0]
        query_vector = Vector(query_embedding.tolist())

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                      ms.id,
                      ms.title,
                      ms.content_type,
                      ms.release_year,
                      ms.genres,
                      ms.thumbnail_url,
                                            ms.synopsis,
                      dc.chunk_text,
                      1 - (dc.embedding <=> %s) AS similarity
                    FROM document_chunks dc
                    JOIN movies_series ms ON ms.id = dc.item_id
                    ORDER BY dc.embedding <=> %s
                    LIMIT %s
                    """,
                    (query_vector, query_vector, top_k),
                )
                rows = cur.fetchall()

        candidates = [
            Candidate(
                item_id=row[0],
                title=row[1],
                content_type=row[2],
                release_year=row[3],
                genres=list(row[4]),
                thumbnail_url=row[5],
                synopsis=row[6],
                chunk_text=row[7],
                retrieval_score=float(row[8]),
            )
            for row in rows
        ]
        self.cache.set(cache_key, candidates)
        return candidates, False

    def _rerank(self, query: str, candidates: list[Candidate], top_k: int) -> list[Candidate]:
        if not candidates:
            return []
        pairs = [[query, c.chunk_text] for c in candidates]
        scores = self.reranker.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_k]

    def recommend(self, query: str, top_k: int = 5) -> dict[str, Any]:
        start = time.perf_counter()
        retrieval_start = time.perf_counter()
        candidates, cached = self._retrieve(query, self.settings.retrieve_k)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        rerank_start = time.perf_counter()
        reranked = self._rerank(query, candidates, top_k * 2)
        rerank_ms = (time.perf_counter() - rerank_start) * 1000

        deduplicated: "OrderedDict[int, Candidate]" = OrderedDict()
        for candidate in reranked:
            if candidate.item_id not in deduplicated:
                deduplicated[candidate.item_id] = candidate
            if len(deduplicated) >= top_k:
                break
        final_recommendations = list(deduplicated.values())

        payload_items = [
            {
                "title": c.title,
                "content_type": c.content_type,
                "release_year": c.release_year,
                "genres": c.genres,
                "thumbnail_url": c.thumbnail_url,
                "similarity_score": round(c.retrieval_score, 4),
                "rerank_score": round(c.rerank_score, 4),
                "reason": c.synopsis,
            }
            for c in final_recommendations
        ]

        generation_start = time.perf_counter()
        generated_answer = generate_with_context(
            query=query,
            recommendations=payload_items,
            contexts=[c.chunk_text for c in final_recommendations],
            settings=self.settings,
        )
        generation_ms = (time.perf_counter() - generation_start) * 1000
        total_ms = (time.perf_counter() - start) * 1000

        self.monitor.log(
            QueryMetrics(
                query=query,
                cached=cached,
                retrieved_count=len(candidates),
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
            )
        )

        return {
            "query": query,
            "generated_answer": generated_answer,
            "recommendations": payload_items,
            "cached": cached,
        }
