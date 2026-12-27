# TRAMA

**Detección de redes de fraude en solicitudes de crédito, sin señalar a quienes comparten datos por razones legítimas.**

Compartir un teléfono, un domicilio o un aval no es fraude: las familias, los mercados y los garantes comunes lo hacen todos los días. Por eso una regla del tipo "mismo teléfono = alerta" llena de falsas alarmas al equipo de investigación. TRAMA convierte las solicitudes en una red, mide qué tan raro es cada vínculo, busca primero la explicación inocente y entrega al especialista **casos priorizados con evidencia**. La decisión siempre es humana.

## Resultados actuales (Fase 1, datos sintéticos)

| | Regla simple | TRAMA (Fase 1) |
|---|---|---|
| Solicitudes alertadas | 2 184 | **546** (−75 %) |
| Precisión | 10,6 % | **41,4 %** |
| Fraude encontrado (recall) | 100 % | 97,8 % |
| Inocentes difíciles alertados (familias, mercados, avales, teléfonos institucionales) | 1 953 | **170** |
| Fraude oculto detectado (tipología reservada, no se usa para entrenar) | — | 87 % |

*8 231 solicitudes sintéticas, perfil Perú, semilla 42, capacidad de revisión de 40 casos. Se regeneran con `make data`.*

## Validación externa: IBM AML

TRAMA también se probó con [IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml): cuentas y transferencias en lugar de solicitudes.

**Resultado principal — HI-Medium** (32 millones de transferencias, procesadas con DuckDB en una laptop de 12 GB). Todas las decisiones se tomaron en validación y la prueba se midió **una sola vez**, con 2 000 alertas por método:

| Método | Precisión | Margen 95 % | × azar |
|---|---|---|---|
| **TRAMA v4 (modelo por cuenta + red)** | **26,2 %** | 24,4 – 28,2 % | **44×** |
| TRAMA v4 (solo cuenta) | 24,5 % | 22,7 – 26,4 % | 41× |
| Regla: más contrapartes nuevas | 9,2 % | 8,0 – 10,5 % | 15× |
| Regla: más ACH (artefacto del generador) | 9,3 % | 8,2 – 10,7 % | 16× |

**Examen final en Kaggle — LI-Medium** (31 millones de transferencias, menos lavado y 78 % sin patrón conocido; [notebooks](notebooks/)):

| Método | Precisión | Margen 95 % | × azar |
|---|---|---|---|
| TRAMA (modelo por cuenta + red, 8 000 árboles) | 7,3 % | 6,3 – 8,6 % | 24× |
| Regla: más contrapartes nuevas | 7,1 % | 6,1 – 8,4 % | 23× |
| Regla: más ACH (artefacto) | 5,6 % | 4,7 – 6,7 % | 18× |

En el escenario difícil, **el modelo empata con la regla simple**. El análisis de errores mostró por qué (las falsas alarmas tienen el mismo perfil que el lavado) y destapó un error de método propio (la validación decidía a la vez cuándo parar y quién ganaba), que ya está corregido y cubierto por pruebas.

Validaciones previas, más pequeñas: la regla de contrapartes nuevas logró 8,2 % en HI-Small (20× el azar) y 6,3 % en LI-Small (26,5×).

Lo más valioso es el proceso: un **diagnóstico de señales** descartó supuestos falsos, un primer modelo **falló**, se **encontraron y corrigieron dos errores propios** (la parada temprana y la validación de doble uso), una "mejora" resultó ser **ruido** y se descartó con márgenes de error, y cada modelo se midió **una sola vez** en un dataset reservado. Historia completa: [docs/resultados_ibm.md](docs/resultados_ibm.md).

```bash
pip install -e ".[dev,external,model]"
python pipelines/ingest_ibm_aml.py --download --to-silver --explore          # HI-Small
python pipelines/ingest_ibm_aml.py --diagnose                                 # qué señales sirven (val)
python pipelines/ingest_ibm_aml.py --size LI-Small --download --to-silver
python pipelines/ingest_ibm_aml.py --v3 --tune-on HI-Small --size LI-Small    # medición final

# A escala (32 M de filas en una laptop de 12 GB) con DuckDB y el modelo v4
python pipelines/ibm_scale.py --size HI-Medium --download --silver --model
```

## App interactiva

No es un dashboard: permite **probar** a TRAMA.

- **Analiza una cuenta:** elige un caso real del examen o mueve los valores tú misma. TRAMA da su puntaje, lo compara con la regla simple y explica con SHAP qué subió o bajó el riesgo.
- **Simulador de capacidad:** ¿cuántas alertas puede revisar tu equipo? Mira cuánto lavado se encuentra, cuántas falsas alarmas cuesta y en qué presupuesto conviene el modelo o la regla.

```bash
# 1) Descarga el Output "trama_model" del notebook 02 de Kaggle y descomprímelo en models/trama_model/
pip install -e ".[api,model]"
uvicorn api.main:app --reload            # http://localhost:8000/docs
cd web && npm install && npm run dev     # http://localhost:3000
```

## Cómo funciona

```
Fuentes ──► Bronze ──► Silver ──────────► Gold ──────────────► API ──► Web
           (crudo)   (limpio, sin datos  (grafo, casos,      FastAPI   Next.js
                     personales, esquema  índice de riesgo,
                     común)               métricas, JSON)
```

1. **Grafo:** cada solicitud se une con sus datos (teléfono, dispositivo, domicilio, negocio) y con sus referencias y avales.
2. **Rareza:** cada vínculo pesa `log(N / solicitudes que usan ese dato)`. Un dato presente en muchas solicitudes de varias zonas se trata como institucional y casi no pesa.
3. **Casos:** el algoritmo de Leiden agrupa las solicitudes muy conectadas. Cada grupo es un caso.
4. **Legitimidad:** se evalúa si el caso se explica por una familia, un mercado, un aval común o un dato institucional. Esto **baja** el índice, pero no lo anula. Las variables sensibles solo pueden bajar una alerta, nunca subirla.
5. **Índice de riesgo:** dispositivo compartido, referencias en círculo, ráfaga de solicitudes, GPS incoherente, identidad reciente y rareza. Es una **prioridad para revisión, no una probabilidad de fraude**.
6. **Evaluación:** siempre contra la regla simple.

## Inicio rápido

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make data        # o: python pipelines/run_all.py
make test        # o: pytest
```

Otro país o tamaño: `python pipelines/run_all.py --country mx --n 20000`

## Estructura

```
configs/            base.yaml (parámetros) y countries/*.yaml (perfiles por país)
data/               bronze/ silver/ gold/  (no se suben al repositorio)
pipelines/          ingest.py → clean.py → build.py   (+ ingest_ibm_aml.py)
src/trama/
  generator/        generador sintético configurable por país
  cleaning.py       normalización, resolución de entidades (RapidFuzz), seudonimización
  graph/            grafo con rareza y detección de comunidades (Leiden)
  legitimacy.py     filtro de explicación legítima
  features.py       variables por caso
  scoring.py        índice de riesgo de la Fase 1
  evaluation.py     comparación con la regla simple
  export.py         JSON para la web
  models/           Fase 2 · Isolation Forest, LightGBM, SHAP
  adversarial/      Fase 3 · algoritmo genético (DEAP)
  agents/           Fase 4 · Acusador, Defensor y Verificador (LangGraph)
notebooks/          01 · EDA en Kaggle · 02 · entrenamiento y examen final
models/             modelo entrenado (se descarga de Kaggle; no se sube)
api/                Fase 5 · FastAPI
web/                Fase 5 · Next.js
tests/              pytest
docs/               arquitectura, datos y licencias, roadmap
```

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 1 | Generador, Bronze/Silver/Gold, grafo, legitimidad, índice, evaluación | ✅ Funciona y tiene pruebas |
| 2 | Isolation Forest + LightGBM + SHAP | 🟡 Código base probado; falta endurecer los datos |
| 3 | Algoritmo genético adversario | 🟡 Motor listo; falta conectar el generador |
| 4 | Agentes con LangGraph | 🟡 Flujo y pausa humana probados en modo sin API |
| 5 | API y web | 🟡 "Analiza una cuenta" y simulador de capacidad funcionan; faltan "Arma tu red" y el modo adversario |
| Ext. | Validación con IBM AML (HI-Small, LI-Small, HI-Medium, LI-Medium) | ✅ Cerrada: el modelo gana en HI-Medium y empata con la regla en LI-Medium |

Detalle en [docs/roadmap.md](docs/roadmap.md).

## Datos y licencias

Los datos de la demo son **sintéticos** y se generan con el código. Las fuentes externas (IBM AML) se descargan con un script y no se redistribuyen. Ver [docs/datos.md](docs/datos.md).

## Licencia

Código bajo licencia MIT.
