from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import ndcg_score

from app.rag import RAGPipeline


def precision_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    hits = sum(1 for item in predicted[:k] if item in relevant)
    return hits / k


def recall_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in predicted[:k] if item in relevant)
    return hits / len(relevant)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    eval_file = project_root / "data" / "eval_queries.json"
    evaluation_data = json.loads(eval_file.read_text(encoding="utf-8"))
    rag = RAGPipeline()

    k = 5
    precision_values: list[float] = []
    recall_values: list[float] = []
    ndcg_values: list[float] = []

    for test_case in evaluation_data:
        result = rag.recommend(test_case["query"], top_k=k)
        predicted_titles = [item["title"] for item in result["recommendations"]]
        relevant = set(test_case["relevant_titles"])
        precision_values.append(precision_at_k(predicted_titles, relevant, k))
        recall_values.append(recall_at_k(predicted_titles, relevant, k))

        predicted_relevance = [1 if title in relevant else 0 for title in predicted_titles]
        ideal_relevance = sorted(predicted_relevance, reverse=True)
        ndcg_values.append(
            float(ndcg_score(np.asarray([ideal_relevance]), np.asarray([predicted_relevance])))
        )

    print(
        json.dumps(
            {
                "Precision@5": round(float(np.mean(precision_values)), 4),
                "Recall@5": round(float(np.mean(recall_values)), 4),
                "NDCG@5": round(float(np.mean(ndcg_values)), 4),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

