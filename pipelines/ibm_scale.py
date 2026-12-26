"""IBM AML a escala (HI-Medium, LI-Medium) con DuckDB y el modelo v4.

Pensado para una laptop con ~12 GB de RAM: DuckDB usa como máximo `ibm_aml.scale.memory_limit`
(6 GB por defecto) y, si necesita más, escribe temporalmente en data/duckdb_tmp/.

Uso:
  python pipelines/ibm_scale.py --size HI-Medium --download     # ~3 GB, se puede reanudar
  python pipelines/ibm_scale.py --size HI-Medium --silver       # CSV → Silver con DuckDB
  python pipelines/ibm_scale.py --size HI-Medium --model        # TRAMA v4 (decide en val, mide en test)
  python pipelines/ibm_scale.py --size HI-Medium --diagnose-unpatterned   # qué separa al lavado sin patrón
  python pipelines/ibm_scale.py --size HI-Medium --v5-decision            # ¿v5 mejora a v4? (solo val)

HI-Medium nunca se usó para ajustar nada: su ventana de prueba es un examen limpio.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import ingest_ibm_aml as ibm_io
import pandas as pd

from trama import ibm_duck as D
from trama import ibm_scale as S
from trama.config import load_config
from trama.io import write_json


def silver(cfg: dict, size: str) -> dict:
    bronze = Path(cfg["paths"]["bronze"]) / "ibm_aml"
    out = Path(cfg["paths"]["silver"]) / "ibm_aml" / size
    patterns = ibm_io.read_patterns(cfg, size)
    print(f"Procesando {size} con DuckDB (máx. {cfg['ibm_aml']['scale']['memory_limit']} de RAM)...")
    rep = D.to_silver(cfg, size, bronze, out, patterns)
    write_json(rep, cfg, "silver", f"ibm_aml/{size}/cleaning_report")
    print(f"[silver] {rep['transferencias_originales']:,} transferencias · quitadas "
          f"{rep['autotransferencias_quitadas']:,} autotransferencias · {rep['fuera_de_periodo']:,} "
          f"fuera de periodo ({rep['fuera_de_periodo_con_lavado_%']} % lavado) apartadas")
    for split, v in sorted(rep["por_split"].items()):
        print(f"    {split:<14} {v['transferencias']:>12,} transferencias · {v['con_lavado']:>7,} con lavado")
    shutil.rmtree(Path(cfg["paths"]["bronze"]).parent / "duckdb_tmp", ignore_errors=True)
    return rep


def model(cfg: dict, size: str) -> dict:
    sdir = Path(cfg["paths"]["silver"]) / "ibm_aml" / size
    labels = pd.read_parquet(sdir / "labels.parquet", columns=["application_id", "pattern"])
    labels = labels[labels["pattern"] != "normal"]
    m = S.run(cfg, size, (sdir / "relations.parquet").as_posix(), labels)
    write_json(m, cfg, "gold", f"ibm_aml/{size}_v4_metrics")

    budget = m["presupuesto_alertas"]
    print(f"\n=== TRAMA v4 · medido UNA vez en {size} · prueba ===")
    print(f"  {m['cuentas_prueba']:,} cuentas · {m['cuentas_con_lavado_prueba']:,} con lavado · "
          f"presupuesto {budget:,} alertas por método · oficial: "
          f"{m['decision_en_validacion']['oficial']}\n")
    print(f"  {'Método':<34}{'Precisión':>10}{'margen 95 %':>16}{'Recall':>9}{'Aciertos':>10}{'× azar':>8}")
    base = max(m["resultados"]["al azar"]["precision"],
               m["cuentas_con_lavado_prueba"] / m["cuentas_prueba"])
    for name, r in m["resultados"].items():
        lo, hi = r["ic95_precision"]
        mark = "  ← oficial" if name == m["decision_en_validacion"]["oficial"] else ""
        print(f"  {name:<34}{r['precision']:>10.1%}{f'{lo:.1%} – {hi:.1%}':>16}{r['recall']:>9.1%}"
              f"{r['aciertos']:>10,}{r['precision'] / base:>8.1f}{mark}")
    print("\n  Recall del método oficial por patrón:")
    for pat, v in m["recall_por_patron_oficial"].items():
        print(f"    {pat:<20} {v:.1%}")
    if m["importancia_shap"]:
        print("\n  Señales que más pesan (SHAP):")
        for k, v in m["importancia_shap"].items():
            print(f"    {k:<24} {v:.4f}")
    print(f"\n  ({m['segundos'] / 60:.1f} min)")
    shutil.rmtree(Path(cfg["paths"]["bronze"]).parent / "duckdb_tmp", ignore_errors=True)
    return m


def diagnose_unpatterned(cfg: dict, size: str) -> dict:
    from trama import ibm_unpatterned as U

    sdir = Path(cfg["paths"]["silver"]) / "ibm_aml" / size
    print(f"Diagnosticando el lavado sin patrón en {size} · validación (unos minutos)...")
    d = U.diagnose(cfg, sdir, "val")
    U.print_report(d)
    write_json(d, cfg, "gold", f"ibm_aml/{size}_val_unpatterned_diagnosis")
    shutil.rmtree(Path(cfg["paths"]["bronze"]).parent / "duckdb_tmp", ignore_errors=True)
    return d


def v5_decision(cfg: dict, size: str) -> dict:
    sdir = Path(cfg["paths"]["silver"]) / "ibm_aml" / size
    labels = pd.read_parquet(sdir / "labels.parquet", columns=["application_id", "pattern"])
    labels = labels[labels["pattern"] != "normal"]
    print(f"v5 vs v4 en {size} · SOLO validación (no se mira la prueba)...")
    d = S.compare_v5_on_val(cfg, (sdir / "relations.parquet").as_posix(),
                            (sdir / "accounts.parquet").as_posix(), labels)
    write_json(d, cfg, "gold", f"ibm_aml/{size}_v5_val_decision")
    print(f"\n=== Decisión v5 en validación ({size}) ===")
    print(f"  {'Versión':<8}{'Precisión':>10}{'margen 95 %':>16}{'Iter.':>7}"
          f"{'Recall sin patrón':>19}{'Recall con patrón':>19}")
    for k, r in d["resultados_val"].items():
        lo, hi = r["ic95"]
        print(f"  {k:<8}{r['precision_val']:>10.1%}{f'{lo:.1%} – {hi:.1%}':>16}{r['iteraciones']:>7}"
              f"{r['recall_sin_patron']:>19.1%}{r['recall_con_patron']:>19.1%}")
    print(f"\n  Mejora: {d['mejora']:+.1%} · mínima exigida: {d['mejora_minima_exigida']:.1%} → "
          + ("v5 SUPERA a v4: vale la pena el examen final en LI-Medium"
             if d["adoptar_v5"] else "v5 NO supera a v4: no hace falta descargar LI-Medium"))
    print(f"\n  ({d['segundos'] / 60:.1f} min)")
    shutil.rmtree(Path(cfg["paths"]["bronze"]).parent / "duckdb_tmp", ignore_errors=True)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="HI-Medium", choices=ibm_io.SIZES)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--silver", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--v5-decision", action="store_true",
                    help="¿mejoran las señales nuevas? compara v5 vs v4 SOLO en validación")
    ap.add_argument("--diagnose-unpatterned", action="store_true",
                    help="qué separa al lavado SIN patrón (ventana de validación)")
    args = ap.parse_args()
    if not (args.download or args.silver or args.model or args.diagnose_unpatterned
            or args.v5_decision):
        ap.error("indica al menos un paso: --download, --silver, --model, "
                 "--diagnose-unpatterned o --v5-decision")
    config = load_config()
    if args.download:
        ibm_io.download(config, args.size)
    if args.silver:
        silver(config, args.size)
    if args.model:
        model(config, args.size)
    if args.diagnose_unpatterned:
        diagnose_unpatterned(config, args.size)
    if args.v5_decision:
        v5_decision(config, args.size)
