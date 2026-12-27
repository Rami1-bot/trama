# TRAMA sobre IBM AML: qué se probó, qué falló y qué funcionó

Validación externa con [IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
(HI-Small: 5 millones de transferencias; LI-Small: 7 millones, con menos lavado).
En todas las comparaciones, cada método alerta **2 000 cuentas** (el mismo presupuesto).

## Resultado final: HI-Medium (examen limpio)

32 millones de transferencias, 10 ventanas de entrenamiento, decisión en validación, una sola
medición en prueba (1,46 millones de cuentas, 8 598 con lavado), 2 000 alertas por método:

| Método | Precisión | Margen 95 % | × azar | Aciertos |
|---|---|---|---|---|
| **TRAMA v4 (cuenta + red)** | **26,2 %** | 24,4 – 28,2 % | 44× | 525 |
| TRAMA v4 (solo cuenta) | 24,5 % | 22,7 – 26,4 % | 41× | 490 |
| Regla: más contrapartes nuevas | 9,2 % | 8,0 – 10,5 % | 15× | 184 |
| Regla: más ACH (artefacto) | 9,3 % | 8,2 – 10,7 % | 16× | 187 |
| Regla: más contrapartes | 8,3 % | 7,2 – 9,6 % | 14× | 166 |

Lectura honesta:
- El modelo casi **triplica** a la mejor regla y los márgenes no se tocan: la diferencia es real.
- El aporte de la **red** fue claro en validación (68,8 % vs. 62,3 %) pero en prueba es pequeño y
  **no concluyente** (márgenes que se cruzan).
- La caída de validación (68,8 %) a prueba (26,2 %) se explica sobre todo porque la prueba tiene
  la mitad de lavado (0,59 % vs. 1,15 % de las cuentas): medido como "× azar", baja de ~60× a 44×.
- Recall 6,1 %: con 2 000 alertas y 8 598 cuentas de lavado, el máximo posible era 23 %.
- Detecta patrones conocidos (CYCLE 17,6 %, FAN-OUT 15,2 %), pero casi nada del lavado sin
  patrón (0,8 %): es la principal mejora pendiente.
- Señales con más peso (SHAP): montos máximos, contrapartes nuevas, monto inusual respecto de la
  historia, número de transferencias.

## Kaggle (diciembre 2026): ajuste con más capacidad y examen final en LI-Medium

Notebooks: [`notebooks/01_eda_ibm_aml.ipynb`](../notebooks/01_eda_ibm_aml.ipynb) y
[`notebooks/02_entrenamiento_examen_final.ipynb`](../notebooks/02_entrenamiento_examen_final.ipynb).
Kaggle, CPU de 4 núcleos y 34 GB de RAM, sin GPU.

**Análisis exploratorio (HI-Medium, entrenamiento y validación).** El lavado es 1 de cada 936
transferencias y sube con el tiempo (0,094 % en entrenamiento, 0,144 % en validación). El ACH
concentra el 85,8 % del lavado (artefacto). Entre las señales legítimas, las contrapartes nuevas
son la más fuerte (AUC 0,78); los vecinos también aportan (0,67). El 47 % del lavado no sigue
ningún patrón conocido.

**Paso 1 · Ajuste en HI-Medium (validación).**

| Configuración | Precisión en validación | Iteraciones | Minutos |
|---|---|---|---|
| v4 base (2 000 árboles · 10 % normales) | 70,2 % | 1 998 | 7,5 |
| **v4 grande (8 000 árboles · 10 % normales)** ← elegida | **74,5 %** | 4 778 | 16,1 |
| v4 grande + datos (8 000 árboles · 25 % normales) | 73,9 % | 5 184 | 23,6 |

Mejora mínima exigida: 2,8 %. Más árboles superó el margen; más cuentas normales no agregó nada.

**Paso 2 · Examen final en LI-Medium (31 millones de transferencias, medido una sola vez).**
En validación el modelo marcó 12,8 % frente al 7,1 % de la regla, y se eligió como método oficial.

| Método | Precisión (2 000 alertas) | Margen 95 % | × azar |
|---|---|---|---|
| **Modelo (cuenta + red)** ← oficial | **7,3 %** | 6,3 – 8,6 % | 24× |
| Modelo (solo cuenta) | 7,5 % | 6,5 – 8,8 % | 25× |
| Regla: más contrapartes nuevas | 7,1 % | 6,1 – 8,4 % | 23× |
| Regla: más contrapartes | 5,7 % | 4,7 – 6,8 % | 19× |
| Regla: más ACH (artefacto) | 5,6 % | 4,7 – 6,7 % | 18× |
| Al azar | 0,4 % | 0,2 – 0,9 % | 1× |

**Lectura honesta:** en LI-Medium el modelo **empata con la regla simple** (los márgenes se cruzan)
y la red no aporta (−0,2 %, dentro del margen). Tres razones:

1. **El examen es más difícil.** Alrededor del 78 % de las cuentas con lavado de la prueba no sigue
   ningún patrón (47 % en HI-Medium), y los patrones que sí existen se detectan poco
   (CYCLE 7 %, FAN-OUT 5 %, STACK 1 %, RANDOM 0 %).
2. **Techo de información.** Dentro de las alertas, las correctas y las falsas alarmas tienen el
   mismo perfil mediano: cuentas sin historial que reciben de unas 9 contrapartes nuevas y no
   envían nada. Con las variables disponibles no hay forma de separarlas.
3. **Error de método propio.** La validación decidía a la vez cuándo parar de entrenar y si el
   modelo superaba a la regla. La nota del modelo salía inflada (12,8 % en validación frente a
   7,3 % en la prueba; en HI-Medium, 74 % frente a 26 %), mientras la regla, que no se entrena,
   rendía igual en ambas. La prueba nunca se tocó, así que el examen es válido; lo que estuvo
   inflado fue la decisión previa.

**Corrección.** Desde esta versión, las cuentas de validación se reparten al azar en dos mitades:
una solo decide cuándo parar y la otra solo decide qué gana (con la mitad del presupuesto de
alertas). Lo verifican las pruebas de `tests/test_ibm_train.py`. LI-Medium **no se volvió a medir**:
su prueba ya se usó.

**Exploratorio (elegido después de ver los datos, no es resultado del examen).** Con presupuestos
grandes, el modelo sí se separa de la regla: con 16 000 alertas, 4,7 % frente a 3,0 %. Es una pista
para validar en un examen nuevo, no una conclusión.

## Validaciones previas (regla simple)

La regla **"más contrapartes nuevas"** (alertar a las cuentas que empiezan a mover dinero con
más cuentas con las que nunca se habían relacionado) es el método que se sostiene en los dos
datasets, medido sin ajustar nada sobre la ventana de prueba:

| Dataset (ventana de prueba) | Precisión | Margen 95 % | Veces mejor que el azar | Regla ACH (artefacto) |
|---|---|---|---|---|
| HI-Small | 8,2 % | ≈ 7,1 – 9,5 % | 20× | 7,2 % |
| LI-Small (nunca usado para ajustar) | 6,3 % | ≈ 5,3 – 7,5 % | 26,5× | 5,0 % |

## Cronología (resumida)

| Paso | Qué se hizo | Resultado en datos reales | Lección |
|---|---|---|---|
| 1 | Grafo + comunidades + "motivos" diseñados con datos de prueba | 1,4 % (peor que reglas simples) | Los datos de prueba hechos por uno mismo son demasiado optimistas |
| 2 | **Diagnóstico de señales** en validación | Hubs y comercios eran SOSPECHOSOS (lift 79 y 21); montos parecidos y rapidez NO separan; contrapartes nuevas SÍ (lift 6,6–14,2) | Medir antes de suponer |
| 3 | Modelo LightGBM por cuenta + red (v2) | 0,7 %: se detuvo en la iteración 1 | Con una sola ventana de entrenamiento y periodos muy distintos, un modelo complejo no aprende |
| 4 | Índice regla + red + montos, pesos elegidos en validación (v3) | 2,6 % en LI-Small vs. 6,3 % de la regla sola | La "mejora" en validación (8,0 % → 8,8 %) era ruido |
| 5 | Se exige que una mejora supere el margen de error | v3 = regla de contrapartes nuevas | No confundir suerte con mejora |
| 6 | Migración a DuckDB para escalar a HI-Medium (32 M de filas en 12 GB de RAM) | Mismos resultados que pandas (verificado) | Procesar por partes en lugar de cargar todo |
| 7 | **Se encontró un error propio:** la parada temprana vigilaba también el *logloss*, que empeora con `scale_pos_weight`; el modelo se cortaba en la iteración 1 | El fracaso de v2 en HI-Small se debió en parte a este error | Revisar el propio código cuando un resultado no tiene sentido |
| 8 | Modelo v4: 10 ventanas deslizantes, rangos, muestreo, salvaguardas; examen en HI-Medium | **26,2 %** (44× el azar) vs. 9,2 % de la mejor regla | Con datos suficientes y sin el error, el modelo sí generaliza |
| 9 | Diagnóstico del lavado **sin patrón** (41 % del lavado) en validación | Son cuentas de 1–2 transferencias, casi idénticas a las normales; los medios de pago parecían útiles pero eran el artefacto ACH disfrazado | Una proporción que suma 1 puede filtrar lo que se excluyó |
| 10 | v5 = v4 + antigüedad + días activos, decidido solo en validación | +1,5 pts (se exigían 2,8); recall sin patrón 1,0 % vs. 1,1 % → no se adopta y no se gasta LI-Medium | Saber cuándo parar, con números |

## Sobre el error de la parada temprana

LightGBM, además de la métrica pedida (`average_precision`), vigilaba por defecto `binary_logloss`.
Al entrenar con más peso para el lavado (`scale_pos_weight`), el logloss de validación empeora
desde la segunda iteración aunque el ranking mejore, y la parada temprana se activaba por esa
métrica: el modelo quedaba con un solo árbol. Se corrigió fijando `metric="average_precision"` y
`first_metric_only=True`, y hay una prueba (`test_model_v4_actually_learns`) que lo vigila.
El resultado de v2 en HI-Small (0,7 %) queda registrado, pero no es una medida válida del modelo.

## Explicación con una analogía

Una feria con 500 000 personas y unos 1 000 carteristas; los guardias pueden revisar a 2 000.

- **Revisar a los más sociables** ayuda, pero atrapa a vendedores que hablan con todos.
- **Revisar a quienes empiezan a hablar con muchos desconocidos de golpe** funciona mejor:
  el vendedor habla con sus clientes de siempre; el carterista se acerca a extraños.
- En esta feria, muchos carteristas **se disfrazaban de vendedores** (hubs y comercios): dejarlos
  fuera por "legítimos" fue un error que el diagnóstico descubrió.
- El **detective sofisticado** (el modelo) solo vio un día de feria y el día del examen había 50 %
  más de gente: no le sirvió lo aprendido.
- La **"mejora"** de agregar pistas fue como sacar 16 caras más que sellos en 2 000 lanzamientos:
  suerte. En la segunda feria se notó.

## Decisiones de método

- Separación por tiempo 60/20/20; lo que cae fuera del periodo principal (≈ 90 % lavado) se aparta.
- Autotransferencias fuera (11–13 % de las filas).
- El formato ACH no se usa: concentra 87 % del lavado en HI-Small y es un artefacto del generador.
- Toda decisión se toma en validación; la prueba se mide una vez. LI-Small y LI-Medium se usaron
  como exámenes finales.
- Desde diciembre de 2026, la validación se divide en dos mitades: parada temprana y decisión.
- Una combinación solo se adopta si mejora a la regla por más que el margen de error
  (1,96 × error estándar de la diferencia de precisiones).

## Limitaciones

- Datos sintéticos de IBM: los patrones de un banco real pueden ser distintos.
- La regla no detecta bien FAN-IN, CYCLE ni STACK en LI-Small.
- Las cuentas alertadas forman algunas "redes" gigantes al unirlas: falta separar mejor los casos.
- El lavado sin patrón conocido casi no se detecta (0,8 % en HI-Medium). Se intentó con señales
  nuevas y no mejoró: con la información de IBM, es un límite de los datos.
- LI-Medium ya se usó como examen final. Los únicos exámenes limpios que quedan son HI-Large y
  LI-Large (unas 180 millones de transferencias cada uno).
- En LI-Medium, el modelo no supera a la regla de contrapartes nuevas con 2 000 alertas.
