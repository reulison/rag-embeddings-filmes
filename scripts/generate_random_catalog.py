from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from app.config import get_settings

YEAR_RE = re.compile(r"(\d{4})")
LOGGER = logging.getLogger(__name__)


class OmdbApiError(RuntimeError):
    pass


def configure_logging(log_file: str, verbose: bool) -> None:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    # Avoid leaking full request URLs (including apikey) in debug logs.
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def parse_year(raw_year: str | None) -> int:
    if not raw_year:
        return 2000
    match = YEAR_RE.search(raw_year)
    if not match:
        return 2000
    return int(match.group(1))


def parse_rating(raw_rating: str | None) -> float | None:
    if not raw_rating or raw_rating == "N/A":
        return None
    try:
        return float(raw_rating)
    except ValueError:
        return None


def to_catalog_item(payload: dict[str, Any]) -> dict[str, Any]:
    imdb_id = payload.get("imdbID", "")
    title = payload.get("Title", "Título desconhecido")
    year = parse_year(payload.get("Year"))
    genre = payload.get("Genre", "")
    actors = payload.get("Actors", "")
    poster = payload.get("Poster")
    plot = payload.get("Plot", "")

    return {
        "title": title,
        "content_type": "movie",
        "release_year": year,
        "genres": [g.strip() for g in genre.split(",") if g.strip()] or ["Drama"],
        "synopsis": plot if plot and plot != "N/A" else f"{title} é um filme de destaque no catálogo.",
        "cast": [a.strip() for a in actors.split(",") if a.strip() and a.strip() != "N/A"][:6],
        "director": payload.get("Director") if payload.get("Director") != "N/A" else None,
        "country": payload.get("Country") if payload.get("Country") != "N/A" else None,
        "language": payload.get("Language") if payload.get("Language") != "N/A" else None,
        "imdb_rating": parse_rating(payload.get("imdbRating")),
        "thumbnail": poster if poster and poster != "N/A" else f"https://placehold.co/300x450?text={title}",
        "source": f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None,
    }


def fetch_movie_by_imdb_id(session: requests.Session, base_url: str, api_key: str, imdb_id: str) -> dict[str, Any] | None:
    try:
        resp = session.get(
            base_url,
            params={"apikey": api_key, "i": imdb_id},
            timeout=10,
        )

        if resp.status_code == 401:
            payload = resp.json() if resp.content else {}
            error_message = payload.get("Error", "Unauthorized")
            raise OmdbApiError(f"OMDb retornou 401: {error_message}")

        resp.raise_for_status()
        payload = resp.json()

        if payload.get("Response") != "True":
            error_message = payload.get("Error", "Erro desconhecido da OMDb")
            if "Invalid API key" in error_message or "Request limit reached" in error_message:
                raise OmdbApiError(f"OMDb rejeitou a requisição: {error_message}")
            return None

        if payload.get("Type") != "movie":
            return None
        return payload
    except OmdbApiError:
        raise
    except requests.RequestException as exc:
        LOGGER.debug("Falha ao buscar imdb_id=%s", imdb_id, exc_info=exc)
        return None


def thumbnail_exists(session: requests.Session, url: str) -> bool:
    try:
        resp = session.head(url, allow_redirects=True, timeout=10)
        if resp.status_code == 405:
            resp = session.get(url, stream=True, allow_redirects=True, timeout=10)
        return 200 <= resp.status_code < 400
    except requests.RequestException as exc:
        LOGGER.debug("Falha ao validar thumbnail=%s", url, exc_info=exc)
        return False


def generate_random_movies_catalog(count: int, seed: int) -> list[dict[str, Any]]:
    settings = get_settings()
    if not settings.omdb_api_key:
        raise RuntimeError("OMDB_API_KEY não configurada no .env")

    rng = random.Random(seed)
    session = requests.Session()
    base_url = settings.omdb_base_url
    api_key = settings.omdb_api_key

    movies: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    attempts = 0
    max_attempts = count * 400
    progress = tqdm(total=count, desc="Coletando filmes", unit="filme", dynamic_ncols=True)

    try:
        while len(movies) < count and attempts < max_attempts:
            attempts += 1
            number = rng.randint(1_000_000, 9_999_999)
            imdb_id = f"tt{number:07d}"
            if imdb_id in seen_ids:
                continue

            try:
                payload = fetch_movie_by_imdb_id(session, base_url, api_key, imdb_id)
            except OmdbApiError as exc:
                LOGGER.error("Falha definitiva na API OMDb: %s", exc)
                raise RuntimeError(str(exc)) from exc

            if not payload:
                continue

            seen_ids.add(imdb_id)

            plot = payload.get("Plot")
            if not plot or plot == "N/A":
                continue

            poster = payload.get("Poster")
            if not poster or poster == "N/A":
                continue

            if not thumbnail_exists(session, poster):
                continue

            movies.append(to_catalog_item(payload))
            progress.update(1)
            progress.set_postfix(attempts=attempts)
    finally:
        progress.close()

    if len(movies) < count:
        LOGGER.error("Filmes insuficientes: obtidos=%s tentativas=%s solicitado=%s", len(movies), attempts, count)
        raise RuntimeError(
            f"Não foi possível coletar {count} filmes aleatórios (obtidos: {len(movies)} em {attempts} tentativas)."
        )
    LOGGER.info("Catálogo coletado com sucesso: filmes=%s tentativas=%s", len(movies), attempts)
    return movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera catálogo com filmes aleatórios via OMDb.")
    parser.add_argument("--count", type=int, default=200, help="Quantidade de filmes (default: 200)")
    parser.add_argument("--seed", type=int, default=42, help="Seed randômica (default: 42)")
    parser.add_argument(
        "--log-file",
        type=str,
        default="logs/generate_random_catalog.log",
        help="Arquivo de log (default: logs/generate_random_catalog.log)",
    )
    parser.add_argument("--verbose", action="store_true", help="Ativa logs detalhados (DEBUG)")
    parser.add_argument(
        "--output",
        type=str,
        default="data/catalog.json",
        help="Arquivo de saída (default: data/catalog.json)",
    )
    args = parser.parse_args()
    configure_logging(log_file=args.log_file, verbose=args.verbose)

    try:
        movies = generate_random_movies_catalog(count=args.count, seed=args.seed)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(movies, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Catálogo gerado com %s filmes em %s.", len(movies), output_path)
        print(f"Catálogo gerado com {len(movies)} filmes em {output_path}.")
    except Exception:
        LOGGER.exception("Erro durante geração do catálogo")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

