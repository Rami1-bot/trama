import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    """Configuración pequeña que escribe en una carpeta temporal."""
    from trama.config import load_config

    base = tmp_path_factory.mktemp("data")
    overrides = {
        "paths": {"bronze": str(base / "bronze"), "silver": str(base / "silver"),
                  "gold": str(base / "gold")},
        "generator": {
            "n_applicants": 1500,
            "patterns": {
                "fraud_rings": {"count": 8}, "facade_rings": {"count": 3},
                "families": {"count": 80}, "markets": {"count": 3, "size": [15, 25]},
                "shared_guarantors": {"count": 30}, "institutional_phones": {"count": 2},
            },
        },
        "evaluation": {"top_k_cases": 12},
    }
    return load_config(overrides=overrides)


@pytest.fixture(scope="session")
def pipeline_run(small_cfg):
    import build
    import clean
    import ingest

    bronze = ingest.main(small_cfg)
    silver = clean.main(small_cfg)
    metrics = build.main(small_cfg)
    return {"bronze": bronze, "silver": silver, "metrics": metrics, "cfg": small_cfg}
