"""Paso 1: fuentes → Bronze.

Genera los datos sintéticos y los guarda tal como salen (con ruido de formato incluido).
Uso:  python pipelines/ingest.py [--country pe] [--n 8000]
"""

from __future__ import annotations

import argparse
import time

from trama.config import load_config
from trama.generator import generate
from trama.io import write_json, write_table


def main(cfg: dict) -> dict:
    t0 = time.time()
    tables = generate(cfg)
    for name, df in tables.items():
        write_table(df, cfg, "bronze", f"synthetic/{name}")
    write_json({
        "source": "synthetic",
        "country": cfg["country"],
        "seed": cfg["seed"],
        "rows": {k: len(v) for k, v in tables.items()},
        "generated_in_s": round(time.time() - t0, 1),
    }, cfg, "bronze", "synthetic/_manifest")
    print(f"[bronze] {', '.join(f'{k}={len(v)}' for k, v in tables.items())}")
    return tables


def cli_config():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--country", default=None)
    ap.add_argument("--n", type=int, default=None, help="número de solicitantes base")
    args = ap.parse_args()
    overrides = {}
    if args.country:
        overrides["country"] = args.country
    if args.n:
        overrides["generator"] = {"n_applicants": args.n}
    return load_config(args.config, overrides)


if __name__ == "__main__":
    main(cli_config())
