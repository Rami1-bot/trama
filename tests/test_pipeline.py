from trama.cleaning import validate_silver


def test_silver_passes_quality_checks(pipeline_run):
    assert validate_silver(pipeline_run["silver"]) == []


def test_silver_has_no_raw_pii(pipeline_run):
    for table in pipeline_run["silver"].values():
        assert not {"phone", "device_id", "doc_id", "first_name"} & set(table.columns)


def test_trama_alerts_less_than_baseline(pipeline_run):
    m = pipeline_run["metrics"]
    assert m["trama_phase1"]["applications_alerted"] < m["baseline_rule"]["applications_alerted"]


def test_trama_is_more_precise_than_baseline(pipeline_run):
    m = pipeline_run["metrics"]
    assert m["trama_phase1"]["precision"] > m["baseline_rule"]["precision"]


def test_trama_alerts_fewer_hard_innocents(pipeline_run):
    m = pipeline_run["metrics"]
    assert m["trama_phase1"]["hard_innocents_alerted"] < m["baseline_rule"]["hard_innocents_alerted"]


def test_web_export_exists(pipeline_run):
    import json
    from pathlib import Path

    path = Path(pipeline_run["cfg"]["paths"]["gold"]) / "web" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert cases and {"case_id", "risk_index", "graph", "top_signals"} <= set(cases[0])
