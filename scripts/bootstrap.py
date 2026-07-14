from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.database import run_sql_file
from app.posters import OMDbPosterResolver
from app.rag import RAGPipeline


def main() -> None:
    settings = get_settings()
    project_root = Path(__file__).resolve().parents[1]
    schema_path = project_root / "sql" / "schema.sql"
    catalog_path = project_root / "data" / "catalog.json"

    run_sql_file(schema_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    posters_updated = 0
    if settings.omdb_enrich_thumbnails and settings.omdb_api_key:
        resolver = OMDbPosterResolver(
            base_url=settings.omdb_base_url,
            api_key=settings.omdb_api_key,
            timeout_seconds=settings.request_timeout_seconds,
        )
        posters_updated = resolver.enrich_catalog(catalog)
        if posters_updated:
            catalog_path.write_text(
                json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    pipeline = RAGPipeline(settings)
    indexed_chunks = pipeline.index_catalog(catalog)
    print(
        f"Bootstrap concluído: {len(catalog)} itens, {indexed_chunks} chunks indexados, "
        f"{posters_updated} thumbnails originais atualizados."
    )


if __name__ == "__main__":
    main()
