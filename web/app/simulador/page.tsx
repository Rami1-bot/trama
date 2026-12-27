"use client";

// Simulador de capacidad: ¿cuántas alertas puede revisar tu equipo y cuánto lavado encuentra?
import { useEffect, useState } from "react";
import LineChart from "@/components/LineChart";
import { getCurve, num, pct, simulate, type Curve, type SimMethod, type Simulation } from "@/lib/api";

const STEPS = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 25000, 50000];
const NAMES: Record<string, string> = {
  modelo: "TRAMA · cuenta + red",
  solo_cuenta: "TRAMA · solo cuenta",
  regla: "Regla: contrapartes nuevas",
  azar: "Al azar",
};
const COLORS: Record<string, string> = {
  modelo: "#c0392b",
  solo_cuenta: "#e59a8f",
  regla: "#1f5fa8",
  azar: "#555",
};

export default function SimuladorPage() {
  const [step, setStep] = useState(STEPS.indexOf(2000));
  const [cost, setCost] = useState(15);
  const [value, setValue] = useState(400);
  const [sim, setSim] = useState<Simulation | null>(null);
  const [curve, setCurve] = useState<Curve | null>(null);
  const [error, setError] = useState<string | null>(null);
  const budget = STEPS[step];

  useEffect(() => {
    getCurve().then(setCurve).catch((e) => setError(String(e)));
  }, []);
  useEffect(() => {
    const t = setTimeout(() => {
      simulate(budget, cost, value).then(setSim).catch((e) => setError(String(e)));
    }, 150);
    return () => clearTimeout(t);
  }, [budget, cost, value]);

  if (error && !sim)
    return (
      <section>
        <h1>Simulador de capacidad</h1>
        <p className="warn">No pude conectar con la API: {error}</p>
      </section>
    );

  const m = sim?.metodos;
  const diff = m ? m.modelo.aciertos - m.regla.aciertos : 0;
  const overlap = m ? m.modelo.precision_ic95[0] <= m.regla.precision_ic95[1] && m.regla.precision_ic95[0] <= m.modelo.precision_ic95[1] : true;

  return (
    <section>
      <h1>Simulador de capacidad</h1>
      <p className="muted lead">
        Un equipo no puede revisar todas las cuentas. Elige cuántas alertas puede revisar y cuánto cuesta cada revisión,
        y mira cuánto lavado encuentra cada método en el examen final{sim ? ` (${sim.dataset}, ${num(sim.cuentas)} cuentas, ${num(sim.cuentas_con_lavado)} con lavado)` : ""}.
      </p>

      <div className="panel controls">
        <label className="field">
          <span>
            Alertas que el equipo puede revisar: <strong>{num(budget)}</strong>
          </span>
          <input type="range" min={0} max={STEPS.length - 1} value={step} onChange={(e) => setStep(Number(e.target.value))} />
        </label>
        <label className="field">
          <span>Costo de revisar una alerta</span>
          <input type="number" min={0} value={cost} onChange={(e) => setCost(Math.max(0, Number(e.target.value)))} />
        </label>
        <label className="field">
          <span>Valor de encontrar una cuenta de lavado</span>
          <input type="number" min={0} value={value} onChange={(e) => setValue(Math.max(0, Number(e.target.value)))} />
        </label>
      </div>

      {m && (
        <>
          <p className="verdict">
            Con {num(budget)} alertas, TRAMA encuentra{" "}
            <strong>
              {diff >= 0 ? num(diff) : num(-diff)} {diff >= 0 ? "cuentas de lavado más" : "cuentas de lavado menos"}
            </strong>{" "}
            que la regla simple.{" "}
            {overlap
              ? "Los márgenes de error se cruzan: con este presupuesto, la diferencia puede ser suerte."
              : "Los márgenes de error no se cruzan: la diferencia no parece suerte."}
          </p>
          <div className="sim-cards">
            {(["modelo", "solo_cuenta", "regla", "azar"] as const).map((k) => (
              <SimCard key={k} name={NAMES[k]} color={COLORS[k]} r={m[k]} />
            ))}
          </div>
        </>
      )}

      {curve && (
        <div className="charts">
          <div className="panel">
            <h3>Precisión: de cada 100 alertas, cuántas son lavado</h3>
            <LineChart
              x={curve.presupuestos}
              marker={budget}
              yLabel="precisión"
              legend="right"
              series={(["modelo", "solo_cuenta", "regla", "azar"] as const).map((k) => ({
                name: NAMES[k],
                color: COLORS[k],
                values: curve[k].precision,
                dashed: k === "azar" || k === "solo_cuenta",
              }))}
            />
          </div>
          <div className="panel">
            <h3>Recall: qué parte de todo el lavado se encuentra</h3>
            <LineChart
              x={curve.presupuestos}
              marker={budget}
              yLabel="recall"
              series={(["modelo", "solo_cuenta", "regla", "azar"] as const).map((k) => ({
                name: NAMES[k],
                color: COLORS[k],
                values: curve[k].recall,
                dashed: k === "azar" || k === "solo_cuenta",
              }))}
            />
          </div>
        </div>
      )}

      <p className="small muted note">
        El examen oficial se midió una sola vez con 2 000 alertas. Los demás presupuestos se exploran aquí después del
        examen: sirven para entender el comportamiento, no como resultado final. Los montos son supuestos que tú eliges.
      </p>
    </section>
  );
}

function SimCard({ name, color, r }: { name: string; color: string; r: SimMethod }) {
  return (
    <div className="sim" style={{ borderTopColor: color }}>
      <span className="small muted">{name}</span>
      <strong>{num(r.aciertos)}</strong>
      <span className="small">cuentas de lavado encontradas</span>
      <dl>
        <dt>Falsas alarmas</dt>
        <dd>{num(r.falsas_alarmas)}</dd>
        <dt>Precisión</dt>
        <dd>
          {pct(r.precision)} <span className="muted">({pct(r.precision_ic95[0])}–{pct(r.precision_ic95[1])})</span>
        </dd>
        <dt>Recall</dt>
        <dd>{pct(r.recall)}</dd>
        <dt>Resultado neto</dt>
        <dd className={r.neto >= 0 ? "pos" : "neg"}>{num(r.neto)}</dd>
      </dl>
    </div>
  );
}
