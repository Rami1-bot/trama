// Portada: qué es TRAMA, qué resultados tiene y cómo probarlo.
import { getModelInfo, num, pct, type ModelInfo } from "@/lib/api";

export const dynamic = "force-dynamic";

export default async function Home() {
  let info: ModelInfo | null = null;
  try {
    info = await getModelInfo();
  } catch {
    info = null;
  }
  const r = info?.resultados;
  const rows: [string, string][] = [
    ["modelo (cuenta + red)", "TRAMA · cuenta + red"],
    ["regla: más contrapartes nuevas", "Regla: contrapartes nuevas"],
    ["regla: más ACH (artefacto)", "Regla: más ACH (artefacto)"],
    ["al azar", "Al azar"],
  ];

  return (
    <section className="hero">
      <h1>Las redes de lavado se esconden entre relaciones normales.</h1>
      <p className="lead">
        TRAMA mira cómo se conecta cada cuenta y cómo se comportan sus vecinos para priorizar qué revisar primero. No
        decide sola: ordena el trabajo de un analista humano y explica cada alerta.
      </p>

      <div className="cta">
        <a className="button" href="/analizar">Analiza una cuenta →</a>
        <a className="button ghost" href="/simulador">Simula la capacidad de tu equipo</a>
      </div>

      {info && r ? (
        <div className="panel">
          <h3>
            Examen final en {info.dataset}: {num(info.cuentas_prueba)} cuentas, {num(info.cuentas_con_lavado_prueba)} con
            lavado, {num(info.presupuesto)} alertas por método
          </h3>
          <table>
            <thead>
              <tr>
                <th>Método</th>
                <th>Precisión</th>
                <th>Margen 95 %</th>
                <th>Cuentas de lavado encontradas</th>
              </tr>
            </thead>
            <tbody>
              {rows
                .filter(([k]) => r[k])
                .map(([k, label]) => (
                  <tr key={k}>
                    <td>{label}</td>
                    <td>{pct(r[k].precision)}</td>
                    <td>
                      {pct(r[k].ic95_precision[0])} – {pct(r[k].ic95_precision[1])}
                    </td>
                    <td>{num(r[k].aciertos)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
          <p className="small muted">
            Medido una sola vez. En este examen difícil (la mayor parte del lavado no sigue ningún patrón), el modelo
            empata con la regla simple. En HI-Medium, con más patrones, el modelo logró 26,2 % frente a 9,2 % de la regla.
          </p>
        </div>
      ) : (
        <p className="muted">
          Levanta la API (<code>uvicorn api.main:app --reload</code>) con el modelo en <code>models/trama_model/</code> para
          ver los resultados.
        </p>
      )}
    </section>
  );
}
