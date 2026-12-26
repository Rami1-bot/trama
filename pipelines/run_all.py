"""Corre el pipeline completo: fuentes → Bronze → Silver → Gold.
Uso:  python pipelines/run_all.py [--country pe] [--n 8000]
"""

import build
import clean
import ingest

if __name__ == "__main__":
    cfg = ingest.cli_config()
    ingest.main(cfg)
    clean.main(cfg)
    build.main(cfg)
