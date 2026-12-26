import { getCases } from "@/lib/api";

export default async function CasesPage() {
  const cases = await getCases();
  return (
    <section>
      <h1>Cola de casos priorizados</h1>
      <p className="muted">El índice es una prioridad para revisión, no una probabilidad de fraude.</p>
      <table>
        <thead>
          <tr>
            <th>#</th><th>Caso</th><th>Índice</th><th>Solicitudes</th><th>Señales principales</th>
            <th>Explicación legítima</th><th>Estado</th>
          </tr>
        </thead>
        <tbody>
          {cases.map((c) => (
            <tr key={c.case_id}>
              <td>{c.rank}</td>
              <td><a href={`/cases/${c.case_id}`}>{c.case_id}</a></td>
              <td>{c.risk_index}</td>
              <td>{c.n_apps}</td>
              <td>{c.top_signals.join(" · ")}</td>
              <td>{Math.round(c.legitimacy.legit_share * 100)} %</td>
              <td>{c.status}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
