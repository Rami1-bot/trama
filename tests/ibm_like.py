"""Genera archivos con el MISMO formato que IBM AML, para probar el pipeline sin descargar nada.

Incluye lo que vimos en los datos reales: hubs (planillas), comercios que reciben de muchos
clientes (inocentes difíciles), autotransferencias, lavado concentrado en ACH, lavado después
del periodo principal y patrones (FAN-OUT, FAN-IN, CYCLE, GATHER-SCATTER, STACK).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FORMATS = ["Cheque", "Credit Card", "ACH", "Cash", "Reinvestment", "Wire", "Bitcoin"]
FORMAT_P = [0.37, 0.26, 0.10, 0.10, 0.06, 0.04, 0.07]


def make_ibm_like(out_dir: Path, n_accounts: int = 20000, n_normal_tx: int = 200000,
                  n_attempts: int = 120, seed: int = 7, size: str = "HI-Small",
                  days: int = 10) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    accounts = [(f"{rng.integers(1, 300):03d}", f"{i:09X}") for i in range(n_accounts)]
    start = pd.Timestamp("2022-09-01")

    def ts(day_max=float(days), base=start):
        return base + pd.to_timedelta(rng.uniform(0, day_max), unit="D")

    rows = []

    def tx(a, b, t, amount, fmt, lav):
        rows.append((t.strftime("%Y/%m/%d %H:%M"), accounts[a][0], accounts[a][1],
                     accounts[b][0], accounts[b][1], round(amount, 2), "US Dollar",
                     round(amount, 2), "US Dollar", fmt, lav))

    # Población normal: cada cuenta tiene 1–4 contrapartes habituales
    regular = {a: rng.integers(0, n_accounts, rng.integers(1, 5)) for a in range(n_accounts)}
    merchants = rng.choice(n_accounts, 300, replace=False)          # reciben de muchos
    hubs = rng.choice(n_accounts, 3, replace=False)                 # planillas
    for _ in range(n_normal_tx):
        a = int(rng.integers(0, n_accounts))
        r = rng.random()
        if r < 0.11:
            b, fmt = a, "Reinvestment"                              # autotransferencia
        elif r < 0.26:
            b, fmt = int(rng.integers(0, n_accounts)), rng.choice(FORMATS, p=FORMAT_P)  # nueva
        elif r < 0.45:
            b, fmt = int(rng.choice(merchants)), rng.choice(FORMATS, p=FORMAT_P)
        else:
            b, fmt = int(rng.choice(regular[a])), rng.choice(FORMATS, p=FORMAT_P)
        tx(a, b, ts(), rng.lognormal(6, 1.2), fmt, 0)
    for h in hubs:                                                  # planilla
        for b in rng.choice(n_accounts, min(3000, n_accounts), replace=False):
            tx(int(h), int(b), ts(), rng.lognormal(7, 0.3), "Wire", 0)

    # Lavado con patrones
    patterns_txt = []
    kinds = ["FAN-OUT", "FAN-IN", "CYCLE", "GATHER-SCATTER", "STACK"]
    for k in range(n_attempts):
        kind = kinds[k % len(kinds)]
        members = [int(x) for x in rng.choice(n_accounts, rng.integers(4, 9), replace=False)]
        t0 = ts(days - 1.0)
        amount = rng.lognormal(8, 0.5)
        pairs = []
        if kind == "FAN-OUT":
            pairs = [(members[0], m) for m in members[1:]]
        elif kind == "FAN-IN":
            pairs = [(m, members[0]) for m in members[1:]]
        elif kind == "CYCLE":
            pairs = [(members[i], members[(i + 1) % len(members)]) for i in range(len(members))]
        elif kind == "GATHER-SCATTER":
            mid = len(members) // 2
            pairs = [(m, members[0]) for m in members[1:mid]] + \
                    [(members[0], m) for m in members[mid:]]
        else:  # STACK
            half = len(members) // 2
            pairs = [(a, b) for a in members[:half] for b in members[half:]]
        start_idx = len(rows)
        for i, (a, b) in enumerate(pairs):
            fmt = "ACH" if rng.random() < 0.87 else rng.choice(["Cheque", "Cash", "Bitcoin"])
            tx(a, b, t0 + pd.Timedelta(hours=int(i * rng.integers(1, 6))),
               amount * rng.uniform(0.9, 1.0), fmt, 1)
        if k % 2 == 0:  # solo la mitad del lavado figura en el archivo de patrones
            patterns_txt.append(f"BEGIN LAUNDERING ATTEMPT - {kind}:  Max {len(members)}")
            patterns_txt += [",".join(map(str, r)) for r in rows[start_idx:]]
            patterns_txt.append(f"END LAUNDERING ATTEMPT - {kind}\n")
    # Lavado fuera del periodo principal (como advierte la ficha de IBM)
    for _ in range(200):
        a, b = (int(x) for x in rng.integers(0, n_accounts, 2))
        tx(a, b, ts(5.0, start + pd.Timedelta(days=days + 1)), rng.lognormal(8, 0.5), "ACH", 1)

    cols = ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
            "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format",
            "Is Laundering"]
    df = pd.DataFrame(rows, columns=cols).sort_values("Timestamp")
    df.to_csv(out_dir / f"{size}_Trans.csv", index=False)
    (out_dir / f"{size}_Patterns.txt").write_text("\n".join(patterns_txt), encoding="utf-8")
