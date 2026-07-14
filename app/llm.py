from __future__ import annotations

from typing import Sequence

import requests

from app.config import Settings


def _fallback_response(query: str, recommendations: Sequence[dict[str, str]]) -> str:
    header = f"Recomendações para: {query}"
    lines = [header]
    for rec in recommendations:
        lines.append(
            f"- {rec['title']} ({rec['content_type']}, {rec['release_year']}): {rec['reason']}"
        )
    return "\n".join(lines)


def generate_with_context(
    query: str,
    recommendations: Sequence[dict[str, str]],
    contexts: Sequence[str],
    settings: Settings,
) -> str:
    if not settings.ollama_url:
        return _fallback_response(query, recommendations)

    prompt = (
        "Você é um assistente de recomendação de filmes e séries.\n"
        "Use apenas o contexto recuperado.\n\n"
        f"Consulta do usuário: {query}\n\n"
        f"Contexto:\n{chr(10).join(contexts[:8])}\n\n"
        "Responda em português brasileiro com justificativas curtas."
    )

    try:
        response = requests.post(
            f"{settings.ollama_url.rstrip('/')}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        generated = payload.get("response", "").strip()
        return generated or _fallback_response(query, recommendations)
    except requests.RequestException:
        return _fallback_response(query, recommendations)

