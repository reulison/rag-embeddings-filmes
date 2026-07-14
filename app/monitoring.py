from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import UTC, datetime
from pathlib import Path

from app.database import execute


@dataclass(slots=True)
class QueryMetrics:
    query: str
    cached: bool
    retrieved_count: int
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float


class RAGMonitor:
    def __init__(self, log_path: str = "rag_metrics.log") -> None:
        self._log_path = Path(log_path)

    def log(self, metrics: QueryMetrics) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            **asdict(metrics),
        }
        with self._log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry) + "\n")
        execute(
            """
            INSERT INTO rag_query_logs (
              query, cached, retrieved_count, retrieval_ms, rerank_ms, generation_ms, total_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                metrics.query[:500],
                metrics.cached,
                metrics.retrieved_count,
                metrics.retrieval_ms,
                metrics.rerank_ms,
                metrics.generation_ms,
                metrics.total_ms,
            ),
        )
