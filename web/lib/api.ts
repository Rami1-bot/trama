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

// ---------------------------------------------------------------- app interactiva (modelo de Kaggle)

export type FeatureInfo = {
  name: string;
  label: string;
  group: "cuenta" | "red";
  binary?: boolean;
  min?: number;
  max?: number;
  step?: number;
  log_amount?: boolean;
};

export type MethodResult = {
  precision: number;
  recall: number;
  aciertos: number;
  ic95_precision: [number, number];
};

export type ModelInfo = {
  dataset: string;
  presupuesto: number;
  params: { n_estimators: number; neg: number };
  n_features: number;
  n_own: number;
  cuentas_prueba: number;
  cuentas_con_lavado_prueba: number;
  oficial: string;
  resultados: Record<string, MethodResult>;
  features: FeatureInfo[];
  example_kinds: Record<string, string>;
};

export type ScoreBlock = { score: number; posicion: number; total: number; top_pct: number; alerta: boolean };

export type Contribution = {
  feature: string;
  label: string;
  group: string;
  value: number;
  percentile: number | null;
  contribution: number;
};

export type Analysis = {
  presupuesto: number;
  modelo: ScoreBlock;
  solo_cuenta: ScoreBlock | null;
  regla: ScoreBlock;
  tasa_base: number;
  shap: { base_logodds: number; contribuciones: Contribution[] };
};

export type ExampleSummary = { id: string; pattern: string; label: number; new_cp: number; deg: number };
export type Example = { id: string; label: number; pattern: string; values: Record<string, number> };

export type SimMethod = {
  aciertos: number;
  falsas_alarmas: number;
  precision: number;
  precision_ic95: [number, number];
  recall: number;
  costo: number;
  beneficio: number;
  neto: number;
};

export type Simulation = {
  presupuesto: number;
  cuentas: number;
  cuentas_con_lavado: number;
  dataset: string;
  metodos: Record<"modelo" | "solo_cuenta" | "regla" | "azar", SimMethod>;
};

export type Curve = {
  presupuestos: number[];
} & Record<"modelo" | "solo_cuenta" | "regla" | "azar", { precision: number[]; recall: number[] }>;

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Error ${res.status} en ${path}`);
  return res.json();
}

export const getModelInfo = () => get<ModelInfo>("/model/info");
export const analyze = (values: Record<string, number>) => post<Analysis>("/analyze", { values });
export const getExamples = (kind: string, seed = 0) =>
  get<ExampleSummary[]>(`/examples?kind=${encodeURIComponent(kind)}&n=8&seed=${seed}`);
export const getExample = (id: string) => get<Example>(`/examples/${encodeURIComponent(id)}`);
export const simulate = (budget: number, cost: number, value: number) =>
  get<Simulation>(`/simulate?budget=${budget}&cost_per_review=${cost}&value_per_hit=${value}`);
export const getCurve = () => get<Curve>("/curve");

export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)} %`;
export const num = (x: number) => Math.round(x).toLocaleString("es-PE");
