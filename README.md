# rag-embeddings-filmes

App de recomendação de filmes e séries com **RAG + embeddings + PostgreSQL/pgvector + FastAPI**.  
O projeto recebe uma consulta em linguagem natural, busca itens semanticamente próximos no catálogo, reordena os resultados e gera uma resposta final com recomendações explicadas.

## O que o projeto entrega

- API FastAPI para recomendação via `GET` e `POST`
- dashboard visual em `/dashboard`
- indexação vetorial em PostgreSQL com `pgvector`
- chunking e normalização de embeddings
- re-ranking dos resultados
- cache em memória para queries frequentes
- monitoramento básico de latência e volume
- bootstrap automático do banco e da extensão `vector`
- geração e enriquecimento de catálogo via OMDb

## Arquitetura

Fluxo principal:

1. **Catálogo** em `data/catalog.json`
2. **Chunking** do conteúdo descritivo de cada item
3. **Embedding** dos chunks
4. **Persistência vetorial** em PostgreSQL com índice HNSW
5. **Busca Top-K** por similaridade de cosseno
6. **Re-ranking** dos candidatos
7. **Geração da resposta final** com contexto recuperado
8. **Renderização** no dashboard ou retorno JSON pela API

## Stack

| Camada | Tecnologia |
| --- | --- |
| API | FastAPI |
| Banco | PostgreSQL |
| Busca vetorial | pgvector |
| Embeddings | sentence-transformers |
| Re-ranking | CrossEncoder |
| Fallback offline | HashingVectorizer + rerank lexical |
| Dashboard | HTML/CSS/JS servidos pelo FastAPI |

## Estrutura do projeto

```text
app/
  cache.py
  chunking.py
  config.py
  database.py
  embeddings.py
  llm.py
  main.py
  monitoring.py
  posters.py
  rag.py
  schemas.py
data/
  catalog.json
  eval_queries.json
scripts/
  bootstrap.py
  evaluate.py
  generate_random_catalog.py
sql/
  schema.sql
tests/
```

## Requisitos

- Python 3.13+
- PostgreSQL com suporte ao `pgvector`
- Docker Desktop **ou** uma instância PostgreSQL já existente
- Opcional: Ollama para geração local com LLM
- Opcional: token Hugging Face para modelos remotos
- Opcional: chave OMDb para enriquecer thumbnails

## Configuração

Crie o arquivo `.env` a partir do exemplo:

```bash
cp .env.example .env
```

Variáveis principais:

| Variável | Descrição |
| --- | --- |
| `DATABASE_URL` | string de conexão do PostgreSQL |
| `EMBEDDING_MODEL` | modelo de embeddings |
| `RERANK_MODEL` | modelo de reranking |
| `HUGGINGFACE_TOKEN` | token para baixar modelos do Hugging Face |
| `HUGGINGFACE_DISABLE_XET` | desativa CAS/Xet quando necessário |
| `OLLAMA_URL` | URL do Ollama |
| `OLLAMA_MODEL` | modelo usado na geração final |
| `OMDB_API_KEY` | chave OMDb para thumbnails/catálogo |
| `OMDB_ENRICH_THUMBNAILS` | atualiza pôsteres automaticamente no bootstrap |

### Testando o Ollama

#### 1. subir Ollama (em outro terminal)

```bash
ollama serve
PowerShell
```
#### 2. testar se está no ar

```bash
Invoke-RestMethod -Method Get -Uri "http://localhost:11434/api/tags"
```

#### 3. testar geração com llama3.1:8b

```bash
$body = @{
  model = "llama3.1:8b"
  prompt = "Responda apenas: OK"
  stream = $false
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri "http://localhost:11434/api/generate" `
  -ContentType "application/json" `
  -Body $body
```

## Subindo localmente

### Opção 1: com Docker

```bash
docker compose up -d
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.bootstrap
uvicorn app.main:app --reload
```

### Opção 2: com PostgreSQL já instalado

1. Atualize `DATABASE_URL` no `.env`
2. Instale as dependências
3. Rode:

```bash
python -m scripts.bootstrap
uvicorn app.main:app --reload
```

> O bootstrap tenta criar o banco automaticamente quando ele não existe, desde que o usuário informado tenha permissão para isso.

## Como usar

### API

#### `GET /recommendations`

Exemplo:

```text
/recommendations?query=ficção científica com mistério&top_k=5
```

#### `POST /recommendations`

```json
{
  "query": "quero uma série sci-fi com mistério e viagem no tempo",
  "top_k": 5
}
```

Resposta:

```json
{
  "query": "quero uma série sci-fi com mistério e viagem no tempo",
  "generated_answer": "texto final da recomendação",
  "recommendations": [
    {
      "title": "Dark",
      "content_type": "series",
      "release_year": 2017,
      "genres": ["Ficção Científica", "Mistério", "Drama"],
      "thumbnail_url": "https://...",
      "similarity_score": 0.8123,
      "rerank_score": 0.7441,
      "reason": "Alta aderência semântica..."
    }
  ],
  "cached": false
}
```

### Dashboard

Abra:

```text
http://127.0.0.1:8000/dashboard
```

![Dashboard](src/dashboard.png)

O dashboard permite:

- inserir a query
- ajustar `top_k`
- ver a resposta gerada
- visualizar cards com thumbnail, gênero e scores

## Scripts úteis

| Script | Função |
| --- | --- |
| `python -m scripts.bootstrap` | cria schema, garante extensão/banco e indexa catálogo |
| `python -m scripts.evaluate` | roda avaliação de recuperação |
| `python -m scripts.generate_random_catalog --count 200` | gera catálogo aleatório de filmes via OMDb |

## Banco de dados

Tabelas principais:

- `movies_series`: catálogo principal
- `document_chunks`: chunks indexados com embeddings
- `rag_query_logs`: logs de uso e latência

O índice vetorial usa:

- `VECTOR(384)`
- `HNSW`
- `vector_cosine_ops`

## Fallbacks e resiliência

O projeto foi preparado para funcionar mesmo em ambientes limitados:

- se o Hugging Face falhar, usa fallback local de embeddings
- se o reranker remoto falhar, usa reranking lexical
- se o Ollama não estiver disponível, retorna resposta textual fallback
- se não houver poster real, mantém thumbnail placeholder

## Catálogo e thumbnails

O catálogo fica em `data/catalog.json`.

Campos esperados por item:

```json
{
  "title": "Exemplo",
  "content_type": "movie",
  "release_year": 2024,
  "genres": ["Drama"],
  "synopsis": "Descrição",
  "cast": ["Nome 1", "Nome 2"],
  "director": "Diretor",
  "country": "País",
  "language": "Idioma",
  "imdb_rating": 8.1,
  "thumbnail": "https://...",
  "source": "https://www.imdb.com/title/tt1234567/"
}
```

`content_type` aceita:

- `movie`
- `series`
- `filme`
- `série`

O pipeline normaliza esses valores antes de persistir.

## Qualidade e testes

Rodar testes:

```bash
python -m pytest -q
```

Hoje a suíte cobre:

- chunking
- cache TTL
- normalização de `content_type`

## Observações para GitHub

Este repositório já está preparado para publicação com:

- `.gitignore` cobrindo ambiente virtual, logs e caches
- `README.md` com setup e uso
- scripts de bootstrap e geração de catálogo
- dashboard embutido para demonstração

Antes de subir, revise:

1. `.env` **não deve** ir para o repositório
2. `data/catalog.json` deve refletir o catálogo que você quer publicar
3. a `DATABASE_URL` do exemplo deve continuar genérica
4. se usar chaves reais (HF/OMDb), mantenha apenas no `.env`

