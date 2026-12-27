"use client";

// Analiza una cuenta: elige un caso real del examen o cambia los valores, y mira qué opina TRAMA.
import { useEffect, useMemo, useState } from "react";
import {
  analyze,
  getExample,
  getExamples,
  getModelInfo,
  num,
  pct,
  type Analysis,
  type Example,
  type ExampleSummary,
  type FeatureInfo,
  type ModelInfo,
  type ScoreBlock,
} from "@/lib/api";

const KIND_LABELS: Record<string, string> = {
  alerta_correcta: "Alerta correcta",
  falsa_alarma: "Falsa alarma",
  lavado_escapado: "Lavado que se escapa",
  normal: "Cuenta normal",
};

export default function AnalizarPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [kind, setKind] = useState("alerta_correcta");
  const [seed, setSeed] = useState(0);
  const [list, setList] = useState<ExampleSummary[]>([]);
  const [example, setExample] = useState<Example | null>(null);
  const [values, setValues] = useState<Record<string, number>>({});
  const [edited, setEdited] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    getModelInfo().then(setInfo).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!info) return;
    getExamples(kind, seed).then(setList).catch((e) => setError(String(e)));
  }, [info, kind, seed]);

  async function load(id: string) {
    const ex = await getExample(id);
    setExample(ex);
    setValues(ex.values);
    setEdited(false);
    setResult(null);
    run(ex.values);
  }

  async function run(v: Record<string, number> = values) {
    setBusy(true);
    try {
      setResult(await analyze(v));
      setError(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  function change(name: string, v: number) {
    setValues((old) => ({ ...old, [name]: v }));
    setEdited(true);
  }

  const groups = useMemo(() => {
    const f = info?.features ?? [];
    return { cuenta: f.filter((x) => x.group === "cuenta"), red: f.filter((x) => x.group === "red") };
  }, [info]);

  if (error && !info)
    return (
      <section>
        <h1>Analiza una cuenta</h1>
        <p className="warn">No pude conectar con la API: {error}</p>
        <p className="muted">
          Levanta la API con <code>uvicorn api.main:app --reload</code> y revisa que el modelo esté en{" "}
          <code>models/trama_model/</code>.
        </p>
      </section>
    );
  if (!info) return <p className="muted">Cargando el modelo…</p>;

  return (
    <section>
      <h1>Analiza una cuenta</h1>
      <p className="muted lead">
        Elige una cuenta real del examen final ({info.dataset}) o cambia sus valores. TRAMA calcula su riesgo,
        lo compara con la regla simple y explica qué lo subió o lo bajó. El equipo revisa{" "}
        <strong>{num(info.presupuesto)}</strong> alertas de {num(info.cuentas_prueba)} cuentas.
      </p>

      <div className="layout-2">
        <aside className="panel">
          <h3>1 · Elige un caso real</h3>
          <div className="chips">
            {Object.keys(KIND_LABELS).map((k) => (
              <button key={k} className={k === kind ? "chip on" : "chip"} onClick={() => setKind(k)}>
                {KIND_LABELS[k]}
              </button>
            ))}
          </div>
          <p className="small muted">{info.example_kinds[kind]}</p>
          <ul className="cases">
            {list.map((e) => (
              <li key={e.id}>
                <button className={example?.id === e.id ? "case on" : "case"} onClick={() => load(e.id)}>
                  <span className="mono">{e.id.slice(-8)}</span>
                  <span className="small muted">
                    {num(e.new_cp)} nuevas · {num(e.deg)} contrapartes
                  </span>
                </button>
              </li>
            ))}
            {list.length === 0 && <li className="small muted">No hay casos de este tipo.</li>}
          </ul>
          <button className="link" onClick={() => setSeed(seed + 1)}>
            Ver otros casos ↻
          </button>

          <h3>2 · Cambia los valores</h3>
          {Object.keys(values).length === 0 ? (
            <p className="small muted">Primero elige un caso.</p>
          ) : (
            <>
              <FieldGroup title="La cuenta" fields={groups.cuenta} values={values} onChange={change} />
              <FieldGroup title="Su red (vecinos)" fields={groups.red} values={values} onChange={change} />
              <button className="button" disabled={busy} onClick={() => run()}>
                {busy ? "Analizando…" : "Analizar"}
              </button>
            </>
          )}
        </aside>

        <div>
          {!result && <p className="muted">Elige un caso para ver el análisis.</p>}
          {result && (
            <>
              <div className="score-cards">
                <ScoreCard title="TRAMA · cuenta + red" b={result.modelo} budget={result.presupuesto} main />
                {result.solo_cuenta && (
                  <ScoreCard title="TRAMA · solo cuenta" b={result.solo_cuenta} budget={result.presupuesto} />
                )}
                <ScoreCard title="Regla: contrapartes nuevas" b={result.regla} budget={result.presupuesto} />
              </div>

              {example && (
                <div className={`truth ${example.label ? "bad" : "good"}`}>
                  {edited ? (
                    <>Cambiaste valores: esta ya no es la cuenta original, así que no hay respuesta real.</>
                  ) : example.label ? (
                    <>
                      Respuesta real: <strong>lavado</strong>
                      {example.pattern && example.pattern !== "laundering_other"
                        ? ` (patrón ${example.pattern})`
                        : " (sin patrón conocido)"}
                      .
                    </>
                  ) : (
                    <>
                      Respuesta real: <strong>cuenta normal</strong>.
                    </>
                  )}
                </div>
              )}

              <h3>¿Por qué? Lo que más pesó en la decisión</h3>
              <p className="small muted">
                Rojo sube el riesgo, azul lo baja. El percentil compara el valor con todas las cuentas: 99 significa
                que supera al 99 % de ellas.
              </p>
              <ShapBars items={result.shap.contribuciones.slice(0, 10)} />
            </>
          )}
          {error && info && <p className="warn">{error}</p>}
        </div>
      </div>
    </section>
  );
}

function FieldGroup({
  title,
  fields,
  values,
  onChange,
}: {
  title: string;
  fields: FeatureInfo[];
  values: Record<string, number>;
  onChange: (n: string, v: number) => void;
}) {
  return (
    <details open={title === "La cuenta"}>
      <summary>{title}</summary>
      {fields.map((f) =>
        f.binary ? (
          <label key={f.name} className="field check">
            <input
              type="checkbox"
              checked={Boolean(values[f.name])}
              onChange={(e) => onChange(f.name, e.target.checked ? 1 : 0)}
            />
            {f.label}
          </label>
        ) : (
          <label key={f.name} className="field">
            <span>{f.label}</span>
            <div className="field-row">
              <input
                type="range"
                min={f.min ?? 0}
                max={Math.max(f.max ?? 100, values[f.name] ?? 0)}
                step={f.step ?? 1}
                value={values[f.name] ?? 0}
                onChange={(e) => onChange(f.name, Number(e.target.value))}
              />
              <input
                type="number"
                step={f.step ?? 1}
                value={Number((values[f.name] ?? 0).toFixed(2))}
                onChange={(e) => onChange(f.name, Number(e.target.value))}
              />
            </div>
          </label>
        ),
      )}
    </details>
  );
}

function ScoreCard({ title, b, budget, main }: { title: string; b: ScoreBlock; budget: number; main?: boolean }) {
  return (
    <div className={main ? "score main" : "score"}>
      <span className="small muted">{title}</span>
      <strong>
        puesto {num(b.posicion)} <small>de {num(b.total)}</small>
      </strong>
      <span className="small">más riesgosa que el {pct(1 - b.top_pct)} de las cuentas</span>
      <span className={b.alerta ? "badge alert" : "badge"}>
        {b.alerta ? `Entra en las ${num(budget)} alertas` : `Fuera de las ${num(budget)} alertas`}
      </span>
    </div>
  );
}

function ShapBars({ items }: { items: Analysis["shap"]["contribuciones"] }) {
  const max = Math.max(...items.map((i) => Math.abs(i.contribution)), 1e-9);
  return (
    <div className="shap">
      {items.map((i) => (
        <div key={i.feature} className="shap-row">
          <div className="shap-label">
            {i.label}
            <span className="small muted">
              {" "}
              = {Number(i.value.toFixed(2))}
              {i.percentile !== null ? ` · percentil ${Math.round(i.percentile * 100)}` : ""}
            </span>
          </div>
          <div className="shap-track">
            <div className="shap-mid" />
            <div
              className={i.contribution > 0 ? "shap-bar up" : "shap-bar down"}
              style={{
                width: `${(Math.abs(i.contribution) / max) * 50}%`,
                left: i.contribution > 0 ? "50%" : `${50 - (Math.abs(i.contribution) / max) * 50}%`,
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
