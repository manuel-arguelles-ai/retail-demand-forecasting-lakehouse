# Calidad de datos

Este documento explica cómo se controla la calidad en el proyecto, qué herramientas existen para hacerlo y por qué se eligió cada una.

## Las capas del proyecto

De la más preventiva a la más descriptiva:

| Capa | Dónde vive | Qué hace | Qué pasa si falla |
|---|---|---|---|
| **Reglas de limpieza** | `03_silver_sales.py` | Duplicados exactos, tienda desconocida, fecha ilegible (2 formatos), unidades nulas o negativas. | Lo inválido va a `silver.sales_quarantine` con su motivo; nada se pierde en silencio. |
| **Contratos de datos** | `contracts/*.yaml` | Cada tabla declara columnas, tipos, obligatoriedad, rangos, valores permitidos, llave primaria, referencias y reglas propias, con propietario, consumidores y SLA. | Cambiar un contrato es un cambio de código, con revisión. |
| **Constraints de Delta** | `11_calidad.py` | Deriva `NOT NULL` y `CHECK` del contrato y los aplica en las tablas de Silver. | El motor **rechaza** la escritura aunque el código de limpieza tenga un error. |
| **Evaluación del contrato** | `11_calidad.py` → `gold.dq_resultados` | Cuenta, regla por regla, las filas que violan el contrato en Silver y Gold. | El job falla si una regla de severidad `error` no se cumple. |
| **Perfilamiento y deriva** | `11_calidad.py` → `gold.perfil_*` | Estadísticas por columna del lote crudo; compara el lote incremental con el inicial. | Informa (alerta), no detiene: una deriva es una pregunta, no un error. |
| **Perfilamiento de series** | `05_perfilamiento.py` → `gold.ts_perfil_*` | Huecos, ceros, clasificación ADI/CV², estacionariedad (ADF y KPSS), STL y autocorrelación. | Informa; la clasificación se verifica contra el oráculo. |
| **Validación contra un oráculo** | `qa/oraculo.py` + `98_validacion.py` | Recalcula las cifras de control con pandas, sin compartir código con los notebooks, y exige los umbrales de series de tiempo. | El job falla si algo difiere. |
| **Pruebas en el CI** | `tests/` | Los contratos son válidos y los cumple lo que produce el oráculo; un dato corrupto **sí** los viola; las métricas coinciden con cálculos a mano. | El CI falla antes de desplegar. |

## Contratos de datos

Los contratos usan un subconjunto del [Open Data Contract Standard](https://github.com/bitol-io/open-data-contract-standard) (ODCS v3), en YAML. Un fragmento:

```yaml
table: silver.sales
primary_key: [sale_date, store_id, sku_id]
enforce_delta_constraints: true
columns:
  - {name: units,      type: int,    required: true, min: 0, max: 1000}
  - {name: promo_flag, type: int,    required: true, allowed: [0, 1]}
  - {name: store_id,   type: string, required: true, references: silver.stores.store_id}
```

Un solo archivo alimenta tres usos: la **evaluación** en Spark (`11_calidad.py`), los **constraints** de Delta y la **prueba offline** del CI (`qa/contratos.py`). Así el contrato no puede divergir del código sin que algo falle.

## Perfilamiento

El perfilamiento de columnas se hace sobre el **lote crudo** (`bronze.staging_sales`), antes de limpiar, porque es donde se ve la suciedad real: la fecha llega en **2 formatos**, hay una tienda `T99` que no existe, unidades vacías y negativas. La deriva compara el lote incremental con el inicial y solo **informa**.

El perfilamiento propio de series de tiempo (notebook 05) responde otras preguntas: ¿hay huecos y de qué tipo?, ¿qué proporción de ceros tiene cada serie?, ¿qué clase de demanda es (suave, errática, intermitente, a grumos)?, ¿es estacionaria la serie total? ADF y KPSS se reportan juntos porque se contradicen a menudo y la conclusión surge de leerlos a la vez.

## Alternativas para manejar la calidad

La calidad "hecha a mano" (reglas en el código) es el punto de partida más simple, pero existen herramientas que estandarizan partes de ella:

| Herramienta | Qué es | Ventaja | Costo |
|---|---|---|---|
| **Constraints de Delta** (`NOT NULL`, `CHECK`) | Reglas que el motor aplica en cada escritura. | Imposible de saltarse; sin dependencias. | Solo reglas por fila; falla toda la escritura. |
| **Expectations de Lakeflow** (Spark Declarative Pipelines) | `EXPECT … ON VIOLATION DROP ROW / FAIL UPDATE` dentro del pipeline. | Integrado: métricas de calidad en la interfaz y en el *event log*. | Exige que el pipeline sea declarativo (otro modelo de ejecución). |
| **Great Expectations** (GX Core) | Biblioteca de Python con un catálogo grande de *expectations* (`expect_column_values_to_be_between`…), agrupadas en suites, con validaciones y *Data Docs* (informe HTML). | Vocabulario común, muy conocido; funciona sobre Spark y pandas; informe legible. | Una dependencia más, configuración propia (contexto, fuentes, checkpoints) y otro formato de reglas que mantener junto al contrato. |
| **DQX** (Databricks Labs) | Biblioteca para PySpark con reglas en YAML o código, **perfilador que sugiere reglas** y separación automática de filas buenas y en cuarentena. | Hecha para Databricks; cubre perfilamiento y cuarentena. | Proyecto de laboratorio, no producto soportado. |
| **Soda Core** | Reglas en YAML (SodaCL) ejecutadas contra la tabla. | Sintaxis simple, legible por analistas. | Otra herramienta y otro lenguaje de reglas. |
| **Deequ / PyDeequ** | Biblioteca de Amazon sobre Spark: métricas, restricciones y detección de anomalías. | Eficiente a gran escala, nativa de Spark. | Se programa en Scala/Java o con un envoltorio de Python; menos cómoda que las alternativas nuevas. |
| **Data Quality Monitoring** (antes Lakehouse Monitoring) | Servicio de Databricks que perfila tablas de Unity Catalog y detecta deriva y anomalías de frescura y completitud. | Cero código para el perfil continuo. | Es del servicio: no define reglas de negocio por sí solo. |

### Cómo elegir

- **Reglas que no deben violarse nunca** → constraints de Delta o expectations con `FAIL`.
- **Reglas que deben contarse y revisarse** → una evaluación como la de `11_calidad.py` o una suite de GX, con resultados en una tabla.
- **Qué hay en los datos y cómo cambia** → perfilamiento (DQX, Lakehouse Monitoring o, como aquí, un perfil propio).

### Por qué este proyecto no usa Great Expectations

Great Expectations es una elección razonable, y en un equipo que ya lo usa convendría seguir con él. Aquí se prefirió una evaluación propia y pequeña por tres razones:
1. **Una sola fuente de verdad.** El contrato en YAML ya describe cada tabla; añadir GX significaría mantener además las suites, o generarlas desde el contrato.
2. **Las pruebas offline.** El mismo contrato se evalúa en pandas en el CI, sin Spark y sin una dependencia pesada.
3. **Tamaño.** La evaluación cabe en un notebook y su resultado es una tabla Delta que cualquiera puede consultar.

Si el volumen de reglas crece, el camino natural es generar las *expectations* de GX (o las reglas de DQX) **desde** los contratos, en lugar de escribirlas aparte.

## Hallazgos durante la implementación

- **Delta cuenta un `CHECK` que da `NULL` como violación.** Las columnas opcionales necesitan `col IS NULL OR col >= 0`. El generador de constraints distingue `required: true`.
- **Un constraint que no se prueba no sirve.** La validación inserta unidades negativas y exige que Delta las rechace por el constraint, y que no deje filas.
- **Un atípico no es una violación de contrato.** El contrato permite hasta 1.000 unidades por día; una venta de 558 es un dato válido que el modelo de anomalías debe marcar, no que la capa de calidad debe rechazar.
- **Los huecos dispersos por cuarentena afectan a las series.** Las filas rechazadas (~0,7 %) dejan huecos en el panel; un criterio de «semana completa al 100 %» invalidaba todas las semanas de una tienda de 60 productos. Se usa «≥ 95 % de las celdas esperadas» con corrección por la fracción observada.
