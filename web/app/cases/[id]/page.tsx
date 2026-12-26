// Ficha del caso. TODO (Fase 5):
//  - Dibujar el grafo con Sigma.js o Cytoscape.js (c.graph.nodes / c.graph.links).
//  - Panel de agentes con streaming (Acusador, Defensor, Verificador).
//  - Botones de decisión → POST /cases/{id}/decision.
import { getCase } from "@/lib/api";

export default async function CasePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const c = await getCase(id);
  return (
    <section>
      <h1>Caso {c.case_id}</h1>
      <p>
        Índice <strong>{c.risk_index}</strong> · posición {c.rank} · {c.n_apps} solicitudes ·{" "}
        {c.total_amount.toLocaleString("es-PE")} en total
      </p>
      <p className="muted">{c.risk_note}</p>
      <h2>Señales principales</h2>
      <ul>{c.top_signals.map((s) => <li key={s}>{s}</li>)}</ul>
      <h2>Explicación legítima evaluada</h2>
      <ul>
        <li>Familia: {c.legitimacy.family ? "sí" : "no"}</li>
        <li>Mercado: {c.legitimacy.market ? "sí" : "no"}</li>
        <li>Aval común: {c.legitimacy.guarantor ? "sí" : "no"}</li>
      </ul>
      <h2>Red del caso</h2>
      <p className="muted">
        {c.graph.nodes.length} nodos · {c.graph.links.length} vínculos (grafo interactivo pendiente)
      </p>
    </section>
  );
}
