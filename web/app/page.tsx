// Portada tipo "caso de estudio". TODO (Fase 5): reemplazar por el diseño final.
import { getMetrics } from "@/lib/api";

export default async function Home() {
  let m: Record<string, any> | null = null;
  try {
    m = await getMetrics();
  } catch {
    m = null;
  }
  const base = m?.baseline_rule;
  const trama = m?.trama_phase1;

  return (
    <section className="hero">
      <h1>Compartir un dato no es fraude.</h1>
      <p>
        TRAMA encuentra redes de fraude en solicitudes de crédito sin señalar a familias, mercados ni
        avales comunes. Prioriza casos, explica la evidencia y deja la decisión al especialista.
      </p>
      {base && trama ? (
        <div className="kpis">
          <div>
            <span>Regla simple</span>
            <strong>{base.applications_alerted}</strong> alertas · {(base.precision * 100).toFixed(1)} % precisión
          </div>
          <div>
            <span>TRAMA</span>
            <strong>{trama.applications_alerted}</strong> alertas · {(trama.precision * 100).toFixed(1)} % precisión
          </div>
          <div>
            <span>Fraude oculto detectado</span>
            <strong>{(trama.recall_facade_ring * 100).toFixed(0)} %</strong>
          </div>
        </div>
      ) : (
        <p className="muted">Levanta la API (make api) para ver las métricas.</p>
      )}
      <a className="button" href="/cases">Ver cola de casos →</a>
    </section>
  );
}
