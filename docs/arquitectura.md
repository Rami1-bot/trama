# Arquitectura

## Capas de datos (arquitectura medallón)

| Capa | Contenido | Regla |
|---|---|---|
| **Bronze** | Datos tal como llegan: salida del generador (con ruido de formato a propósito) y fuentes externas | No se modifica nunca. Se puede reprocesar todo desde aquí |
| **Silver** | Datos limpios, sin datos personales en claro y con un **esquema común** | Toda fuente nueva debe terminar en este formato |
| **Gold** | Tablas listas para usar: aristas con peso, casos, índice, métricas y JSON para la web | Lo que consumen el modelo, la API y la web |

Formato: Parquet. Consultas ad hoc: DuckDB (`duckdb -c "select * from 'data/gold/cases_scored.parquet' limit 5"`).

### Esquema común de Silver

| Tabla | Columnas clave | Descripción |
|---|---|---|
| `applications` | application_id, applied_at, amount, district, coordenadas, antigüedad del teléfono y del dispositivo, last_name_key | Una fila por solicitud |
| `links` | application_id, attr_type, attr_key, district, applied_at | Qué dato usa cada solicitud (formato largo) |
| `relations` | application_id, related_application_id, rel_type | Referencias y avales |
| `labels` | application_id, is_fraud, pattern, group_id, holdout | Verdad conocida. **Solo para evaluar** |
| `markets` | addr_key, district | Directorio de mercados (equivalente al de INEI) |

Todos los `*_key` son seudónimos (SHA-256 con sal). La sal se lee de la variable de entorno `TRAMA_HASH_SALT`.

## Flujo de Gold

```
links + markets ──► score_links (rareza, hubs, mercados)
relations ────────► score_relations
                         │
                         ▼
                    build_graph (igraph, bipartito)
                         │
                         ▼
                 detect_communities (Leiden; plan B: componentes conectados)
                         │
                         ▼
          build_case_features (+ legitimacy_for_case)
                         │
                         ▼
                 heuristic_score ──► evaluate (vs. regla simple) ──► export (JSON web)
```

## Agentes (Fase 4)

```
caso → Acusador → Defensor → Verificador ─┬─ hechos rechazados y quedan intentos → Acusador
                                          └─ Revisión humana (interrupt) → decisión
```

- El **flujo** es determinista y auditable (LangGraph).
- El **LLM solo redacta** los argumentos, con salida estructurada (Pydantic).
- El **Verificador** acepta solo hechos cuyas evidencias existen en el grafo del caso.
- La **revisión humana** es obligatoria: el grafo se detiene hasta que el especialista decide.

## Salvaguardas

- Ninguna decisión automática sobre clientes.
- Variables sensibles (apellido, zona, tipo de negocio) solo en el filtro de legitimidad: pueden bajar el índice, nunca subirlo. En el modelo de la Fase 2 se fuerza con restricciones monótonas.
- El índice se presenta como prioridad de revisión, no como probabilidad de fraude.
- Cada decisión queda registrada.
