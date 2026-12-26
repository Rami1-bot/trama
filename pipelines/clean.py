"""Paso 2: Bronze → Silver.

Normaliza formatos, une direcciones equivalentes (RapidFuzz), seudonimiza y valida la calidad.
Uso:  python pipelines/clean.py
"""

from __future__ import annotations

from ingest import cli_config

from trama.cleaning import bronze_to_silver, validate_silver
from trama.io import read_table, write_table

BRONZE_TABLES = ["applicants", "applications", "references", "labels", "markets_registry"]


def main(cfg: dict) -> dict:
    bronze = {name: read_table(cfg, "bronze", f"synthetic/{name}") for name in BRONZE_TABLES}
    silver = bronze_to_silver(bronze, cfg)
    problems = validate_silver(silver)
    if problems:
        raise ValueError("La capa Silver no pasó los controles de calidad:\n- " + "\n- ".join(problems))
    for name, df in silver.items():
        write_table(df, cfg, "silver", name)
    print(f"[silver] {', '.join(f'{k}={len(v)}' for k, v in silver.items())}")
    return silver


if __name__ == "__main__":
    main(cli_config())
