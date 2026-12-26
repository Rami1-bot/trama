# Roadmap

## Fase 1 · Datos, grafo e índice de reglas ✅
- [x] Generador sintético configurable por país (Perú, México, EE. UU.)
- [x] Bronze → Silver: normalización, RapidFuzz, seudonimización y controles de calidad
- [x] Silver → Gold: rareza, hubs institucionales, Leiden, variables por caso
- [x] Filtro de legitimidad (familia, mercado, aval común, institucional)
- [x] Índice de riesgo por reglas y comparación con la regla simple
- [x] Exportación JSON para la web
- [x] Pruebas (pytest)
- [ ] Barridos de sensibilidad: prevalencia de fraude (0,1 %, 1 %, 5 %) y camuflaje (0 %, 30 %, 60 %)
- [ ] Calibrar `share_phone_prob` con ENAHO y el tamaño de mercados con SUNAT/INEI
- [ ] (Opcional) Migrar Silver y Gold a dbt + DuckDB

## Fase 2 · Modelo de riesgo 🟡
Código en `src/trama/models/risk.py` (probado en modo básico).
- [x] Isolation Forest (sin etiquetas)
- [x] LightGBM con restricciones monótonas para las variables de legitimidad
- [x] SHAP
- [ ] **Endurecer el generador.** Hallazgo: con los datos actuales el modelo separa perfectamente los casos de prueba (AP = 1,0). Los fraudes son demasiado fáciles. Agregar anillos con señales más débiles, familias con más dispositivos compartidos y ruido en las fechas.
- [ ] **Generalización.** Hallazgo: el modelo detecta solo 3 de 7 casos de fraude oculto, frente a 87 % de las reglas de la Fase 1. Ojo: la comparación favorece a las reglas, porque incluyen la señal de GPS incoherente, que es justo la del fraude oculto. Probar combinar el índice de reglas con el modelo, o usar la señal de Isolation Forest.
- [ ] Partición temporal (entrenar con meses antiguos y probar con recientes)
- [ ] Registrar experimentos con MLflow

## Fase 3 · Prueba adversaria 🟡
Código en `src/trama/adversarial/ga.py`.
- [x] Genoma, decodificación, aptitud y motor DEAP
- [ ] Implementar `scorer(params)`: generar un anillo con esos parámetros y medir su índice
- [ ] `arms_race()`: rondas de evolución y reentrenamiento; guardar `data/gold/arms_race.json`
- [ ] Gráfico de la "carrera armamentista" (% de evasión por ronda)

## Fase 4 · Agentes 🟡
Código en `src/trama/agents/`.
- [x] Esquemas Pydantic (Argument, Verification, CaseFile)
- [x] Herramientas para consultar el grafo y verificar hechos
- [x] Grafo LangGraph con reintento y pausa humana (probado en modo `TRAMA_LLM=mock`)
- [ ] Conectar la API de Claude con salida estructurada
- [ ] Generar y guardar los expedientes de la demo (para no depender de internet)
- [ ] Medir tiempo y costo por expediente

## Fase 5 · API y web 🟡
- [x] FastAPI: `/health`, `/metrics`, `/cases`, `/cases/{id}`, `POST /cases/{id}/decision`
- [x] Next.js: portada con métricas, cola de casos y ficha
- [ ] Grafo interactivo (Sigma.js o Cytoscape.js)
- [ ] Panel de agentes con streaming (SSE)
- [ ] `POST /analyze` para una solicitud nueva
- [ ] Persistencia en Supabase (Postgres + pgvector) y "casos similares"
- [ ] Tailwind + shadcn/ui
- [ ] Despliegue: Vercel (web) y Hugging Face Spaces o Render (API)

## Validación externa · IBM AML ✅
- [x] Descarga con kagglehub (con reintentos) y exploración
- [x] Silver: sin autotransferencias, fuera de periodo apartado, separación 60/20/20 por tiempo
- [x] Gold: filtro de legitimidad (relaciones conocidas, comercios, hubs del pasado), motivos de
      movimiento coordinado, comunidades, índice y comparación con reglas al mismo presupuesto
- [x] Pruebas con datos de formato idéntico (`tests/ibm_like.py`)
- [x] Correr `--build` con los datos reales de HI-Small → **TRAMA 1,4 % vs. 5,8 % de la regla
      "más contrapartes"** (2 000 alertas). El método diseñado con datos de prueba no se sostiene.
- [x] Diagnóstico de señales en `val` (`--diagnose`). Hallazgos con datos reales:
      hubs y comercios son SOSPECHOSOS (lift 79 y 21), los montos del lavado NO se parecen
      (CV 0,99 vs 0,70), la rapidez no separa, las contrapartes NUEVAS sí (lift 6,6–14,2)
- [x] TRAMA v2 (`--model`): LightGBM por cuenta con señales propias y de red, ventanas de igual
      duración, ajuste en `val`, una medición en `test`; ablación sin variables de red
- [x] Correr `--model` con datos reales → **falló** (0,7 %): LightGBM se detuvo en la iteración 1
      (una sola ventana de entrenamiento y ventanas muy distintas entre sí). La regla
      "más contrapartes nuevas" logró 8,2 % (20× el azar) y le ganó incluso al artefacto ACH (7,2 %)
- [x] TRAMA v3 (`--v3`): índice transparente por rangos; pesos elegidos en la validación de
      HI-Small; medición única en la prueba de LI-Small (dataset nunca usado para ajustar)
- [x] Correr `--v3` con datos reales → v3 (w_red=0,5, w_monto=0,25) 2,6 % en LI-Small vs. 6,3 %
      de la regla sola: la mejora en validación (8,0 % → 8,8 %) era ruido
- [x] Márgenes de error (Wilson) en cada resultado y mejora mínima exigida para adoptar cambios
- [x] **Conclusión:** método oficial = regla de contrapartes nuevas (8,2 % HI, 6,3 % LI). Ver
      [resultados_ibm.md](resultados_ibm.md)
- [x] Motor DuckDB (`pipelines/ibm_scale.py`) con memoria limitada; equivalencia con pandas probada
- [x] Error de parada temprana encontrado y corregido (vigilaba `binary_logloss`)
- [x] Modelo v4: ventanas deslizantes cada 12 h, rangos, muestreo de normales, salvaguardas
- [x] **v4 con HI-Medium real:** 26,2 % (44× el azar) vs. 9,2 % de la mejor regla; 1 992 iteraciones
- [x] Intento de mejorar la detección de lavado sin patrón conocido (0,8 % de recall) → **límite de los datos**:
  - [x] Paso 1 · diagnóstico en la validación de HI-Medium (`--diagnose-unpatterned`)
    Hallazgos: el lavado sin patrón son cuentas de 1–2 transferencias, casi idénticas a las
    normales; red y montos casi no lo separan (AUC 0,51–0,60). `share_cheque` y
    `share_credit_card` (AUC ≈ 0,66) se descartan: las proporciones de medio de pago suman 1,
    así que son el artefacto ACH disfrazado. Señales legítimas nuevas: `age_days` (0,62) y
    `active_days` (0,62).
  - [x] Paso 2 · v5 = v4 + `age_days` + `active_days`
  - [x] Paso 3 · decisión en validación: v5 72,5 % vs. v4 71,0 % (+1,5 pts; se exigían 2,8).
        Recall sin patrón: 1,0 % vs. 1,1 %. **v5 no se adopta.**
  - [x] Paso 4 · no se descarga LI-Medium: no hay nada nuevo que examinar
- [ ] Subir `n_estimators` (v4 y v5 llegaron al tope de 2 000 iteraciones: seguían mejorando)
- [ ] Nuevos experimentos: medir solo en LI-Medium (el único dataset que queda sin usar)
- [x] Repetir en LI-Small (menos lavado) para ver si el método se sostiene

**Advertencia:** los parámetros se diseñaron con datos de prueba que imitan los patrones de IBM.
Los resultados que cuentan son los de los datos reales.
