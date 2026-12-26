# Datos y licencias

## Datos sintéticos (fuente principal)

Los genera `src/trama/generator/synthetic.py` a partir de `configs/base.yaml` y del perfil de país.
Se pueden publicar libremente (por ejemplo, en Hugging Face o Kaggle con licencia CC BY 4.0).

| Patrón | Tipo | Cómo se planta |
|---|---|---|
| `fraud_ring` | Fraude | 4–8 identidades nuevas, 1–2 dispositivos compartidos, teléfonos compartidos, referencias en círculo, ráfaga de 7 días, impago temprano ~90 % |
| `facade_ring` | Fraude **reservado** (`holdout`) | Domicilio de negocio fachada, GPS a más de 15 km del domicilio, referencias en estrella, sin dispositivo compartido. **No se usa para entrenar el modelo** |
| `family` | Inocente difícil | Mismo apellido y domicilio; a veces comparten teléfono (35 %) o dispositivo (15 %) |
| `market` | Inocente difícil | 20–45 negocios con la dirección de un mercado del directorio |
| `guarantor` | Inocente difícil | Una persona avala a 2–3 solicitantes |
| `institutional` | Inocente difícil | Un mismo teléfono de trabajo en 50–90 solicitudes de varias zonas |
| `normal` | — | Población base con impago del 5,7 % |

Camuflaje: el 30 % de los miembros de un anillo de fraude cita como referencia a un cliente limpio.
Ruido de formato: el 25 % de los teléfonos, domicilios y apellidos llega con otro formato, para probar la limpieza.

## Fuentes externas

| Fuente | Uso | Licencia | Estado |
|---|---|---|---|
| IBM Transactions for Anti-Money Laundering (Kaggle) | Validar el método de grafos en una red grande, midiendo por tipo de patrón | CDLA-Sharing-1.0 | Descarga, Silver y exploración probadas con HI-Small real; `--build` probado con datos de formato idéntico |
| PaySim / ejemplo de Neo4j | Referencia de diseño para datos personales compartidos | Revisar la del repositorio | Opcional |
| UCI German Credit / LendingClub | Realismo de montos y plazos | Dominio público / CC0 (verificar) | Opcional |

**Regla:** los datos externos no se suben al repositorio (`data/` está en `.gitignore`). Se publica el código que los descarga.

## Parámetros calibrados con fuentes públicas

| Parámetro | Valor | Referencia |
|---|---|---|
| `base_default_rate` | 5,7 % | Mora de cajas municipales en Perú (SBS, febrero de 2026) |
| `families.share_phone_prob` | 35 % | Supuesto. Calibrable con ENAHO (pregunta P316A2: uso del celular de un familiar o amigo) |
| Tamaño de mercados | 20–45 | Supuesto. Calibrable con el directorio de mercados de INEI y el padrón RUC de SUNAT |

Los supuestos sin fuente directa se evalúan con barridos de sensibilidad (Fase 2).

## IBM AML: decisiones de limpieza (y por qué)

| Decisión | Por qué |
|---|---|
| Quitar autotransferencias | Una cuenta que se paga a sí misma no revela ninguna red (eran 11,6 % de HI-Small) |
| Apartar lo que cae fuera del periodo principal | Según la ficha de IBM, es casi todo lavado: usarlo sería una fuga de información |
| Separar 60/20/20 **por tiempo** | Así se evalúa como en la vida real: con el pasado se predice el futuro |
| Hubs y comercios se calculan **con el pasado** | Si se mezclan ventanas, una planilla parece un "abanico" de lavado |
| El formato ACH no entra al índice | Concentra 87 % del lavado en HI-Small: es un artefacto del generador |
| Todas las reglas usan el mismo presupuesto de alertas | Es la única comparación justa |
