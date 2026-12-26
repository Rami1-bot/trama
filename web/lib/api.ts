// Cliente de la API de TRAMA (FastAPI).
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type CaseSummary = {
  case_id: string;
  rank: number;
  risk_index: number;
  risk_note: string;
  n_apps: number;
  total_amount: number;
  top_signals: string[];
  legitimacy: { family: boolean; market: boolean; guarantor: boolean; legit_share: number };
  status: string;
};

export type CaseDetail = CaseSummary & {
  graph: {
    nodes: { id: string; type: string; label: string; is_hub?: boolean; is_market?: boolean }[];
    links: { source: string; target: string; weight: number; kind: string }[];
  };
};

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Error ${res.status} en ${path}`);
  return res.json();
}

export const getCases = () => get<CaseSummary[]>("/cases");
export const getCase = (id: string) => get<CaseDetail>(`/cases/${id}`);
export const getMetrics = () => get<Record<string, any>>("/metrics");
