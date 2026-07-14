from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, Query, Response
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.rag import RAGPipeline
from app.schemas import RecommendationRequest, RecommendationResponse

settings = get_settings()
app = FastAPI(title=settings.app_name)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(settings)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "app": settings.app_name,
        "status": "running",
        "docs": "/docs",
        "dashboard": "/dashboard",
    }


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{settings.app_name} - Dashboard</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f1221;
      --panel: #171a2e;
      --panel-2: #1f2440;
      --text: #e8ebff;
      --muted: #a3abd1;
      --primary: #6ea8fe;
      --ok: #4ade80;
      --err: #f87171;
      --border: #2b3157;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, Roboto, Arial, sans-serif;
      background: linear-gradient(180deg, #0b1020, var(--bg));
      color: var(--text);
    }}
    .container {{
      max-width: 980px;
      margin: 24px auto;
      padding: 0 16px 40px;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
    }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 120px 120px;
      gap: 8px;
      margin-top: 8px;
    }}
    input, button {{
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      padding: 10px 12px;
      font-size: 14px;
    }}
    button {{
      background: var(--primary);
      color: #0a0f1a;
      font-weight: 700;
      cursor: pointer;
    }}
    .status {{
      margin-top: 10px;
      font-size: 13px;
      color: var(--muted);
      min-height: 18px;
    }}
    .status.ok {{ color: var(--ok); }}
    .status.err {{ color: var(--err); }}
    .answer {{
      margin-top: 16px;
      white-space: pre-wrap;
      line-height: 1.45;
    }}
    .cards {{
      margin-top: 14px;
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
      gap: 10px;
    }}
    .card {{
      background: #12162a;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0 0 12px;
      overflow: hidden;
    }}
    .thumb {{
      width: 100%;
      aspect-ratio: 2 / 3;
      object-fit: cover;
      background: #0d1120;
      display: block;
    }}
    .card-body {{
      padding: 12px;
    }}
    .card h4 {{
      margin: 0 0 6px;
      font-size: 15px;
    }}
    .meta {{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .score {{
      font-size: 12px;
      color: #cfd6ff;
      margin-top: 8px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h2>{settings.app_name} - Recomendador de Filmes</h2>
      <a href="/docs" style="color: var(--primary); text-decoration: none;">API Docs</a>
    </div>
    <div class="panel">
      <label for="query">Descreva o que você quer assistir</label>
      <div class="row">
        <input id="query" type="text" placeholder="Ex: ficção científica com mistério e viagem no tempo" />
        <input id="topk" type="number" min="1" max="20" value="6" />
        <button id="runBtn">Buscar</button>
      </div>
      <div id="status" class="status"></div>
    </div>
    <div class="panel" style="margin-top: 12px;">
      <h3 style="margin: 0 0 6px;">Resposta</h3>
      <div id="answer" class="answer">Faça uma busca para receber recomendações.</div>
      <div id="cards" class="cards"></div>
    </div>
  </div>

  <script>
    const queryInput = document.getElementById("query");
    const topkInput = document.getElementById("topk");
    const runBtn = document.getElementById("runBtn");
    const statusEl = document.getElementById("status");
    const answerEl = document.getElementById("answer");
    const cardsEl = document.getElementById("cards");

    function setStatus(text, type = "") {{
      statusEl.textContent = text;
      statusEl.className = `status ${{type}}`.trim();
    }}

    function renderCards(items) {{
      cardsEl.innerHTML = "";
      for (const item of items) {{
        const card = document.createElement("div");
        card.className = "card";
        const thumb = item.thumbnail_url || `https://placehold.co/300x450?text=${{encodeURIComponent(item.title)}}`;
        card.innerHTML = `
          <img class="thumb" src="${{thumb}}" alt="${{item.title}}" loading="lazy" />
          <div class="card-body">
          <h4>${{item.title}}</h4>
          <div class="meta">${{item.content_type}} • ${{item.release_year}}</div>
          <div class="meta">Gêneros: ${{(item.genres || []).join(", ")}}</div>
          <div>${{item.reason}}</div>
          <div class="score">similaridade: ${{item.similarity_score}} | rerank: ${{item.rerank_score}}</div>
          </div>
        `;
        cardsEl.appendChild(card);
      }}
    }}

    async function runSearch() {{
      const query = queryInput.value.trim();
      const topK = Number(topkInput.value || 5);
      runBtn.disabled = true;
      setStatus("Buscando recomendações...");
      try {{
        const params = new URLSearchParams({{
          query: query || "recomendações gerais",
          top_k: String(Math.min(20, Math.max(1, topK)))
        }});
        const resp = await fetch(`/recommendations?${{params.toString()}}`);
        if (!resp.ok) {{
          const errorText = await resp.text();
          throw new Error(`HTTP ${{resp.status}}: ${{errorText}}`);
        }}
        const data = await resp.json();
        answerEl.textContent = data.generated_answer || "Sem resposta gerada.";
        renderCards(data.recommendations || []);
        setStatus(`Consulta: "${{data.query}}" • cache: ${{data.cached ? "sim" : "não"}}`, "ok");
      }} catch (err) {{
        setStatus(`Erro: ${{err.message}}`, "err");
      }} finally {{
        runBtn.disabled = false;
      }}
    }}

    runBtn.addEventListener("click", runSearch);
    queryInput.addEventListener("keydown", (e) => {{
      if (e.key === "Enter") runSearch();
    }});
  </script>
</body>
</html>"""


@app.get("/recommendations", response_model=RecommendationResponse)
def recommendations_get(
    query: str = Query(default="recomendações gerais", min_length=2),
    top_k: int = Query(default=5, ge=1, le=20),
) -> RecommendationResponse:
    return RecommendationResponse.model_validate(
        get_pipeline().recommend(query=query, top_k=top_k)
    )


@app.post("/recommendations", response_model=RecommendationResponse)
def recommendations(payload: RecommendationRequest) -> RecommendationResponse:
    return RecommendationResponse.model_validate(
        get_pipeline().recommend(query=payload.query, top_k=payload.top_k)
    )
