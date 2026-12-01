# Decisiones de diseño

Cada decisión indica su porqué y, cuando existe, la medición que la respalda. Las mediciones locales salen de `tools/` y las del clúster de `qa/evidencia/`.

## Datos y calidad

| # | Decisión | Por qué |
|---|---|---|
| D1 | **Datos sintéticos con verdad conocida y semilla fija** (`data/generar.py`) | Con la verdad a mano se mide qué detecta cada método: los atípicos, el quiebre y los perfiles de demanda están etiquetados en `qa/verdad.json`. Con datos reales solo se mediría el acuerdo con otro método. |
| D2 | **Bronze todo como texto** | Bronze no interpreta: conserva las fechas en dos formatos, los espacios y los valores sucios para poder auditar y reprocesar. Los tipos se aplican en Silver. |
| D3 | **Un día sin fila no es un cero** | Significa tienda cerrada o producto aún no lanzado. Inventar ceros contaminaría rezagos, promedios y escalas. El panel de series usa `NaN` y cada módulo decide qué hacer con él. |
| D4 | **Cuarentena con motivo, no descarte** | Cada fila rechazada queda en `silver.sales_quarantine` con su motivo; entrada = silver + cuarentena + duplicados exactos se cuadra en la validación. |
| D5 | **`MERGE` condicional** | `WHEN MATCHED AND <algo cambió>`: sin esa condición Delta cuenta como actualizadas filas idénticas y una segunda pasada no demostraría idempotencia. Los datos tardíos entran como inserciones y las correcciones como actualizaciones. |
| D6 | **Oráculo en pandas, sin compartir código con los notebooks** | Un cálculo que no comparte código con Spark es una verificación real; si fuera la misma lógica copiada, coincidiría aunque estuviera mal. `qa/esperado.json` es la única fuente de las cifras esperadas. |
| D7 | **Contratos YAML como única fuente para tres usos** | Alimentan la evaluación en Spark, los constraints de Delta y la prueba offline del CI. Subconjunto de ODCS v3. |
| D8 | **Constraints de Delta derivados del contrato** | La limpieza puede tener un error; el motor no. Las columnas opcionales llevan `IS NULL OR …` porque Delta cuenta un `CHECK` que da NULL como violación. La validación inserta una fila inválida y exige el rechazo. |
| D9 | **Un atípico es un dato válido** | El contrato no rechaza una venta de 558 unidades: detectarla es trabajo del modelo (D17), no del contrato. |

## Parametrización

| # | Decisión | Por qué |
|---|---|---|
| D10 | **Nada fijo en el código: `config/parametros.yaml` + variables del bundle** | Orígenes del backtest, horizontes, hiperparámetros, cortes ADI/CV², umbrales de régimen, de PSI y de reentrenamiento, y las condiciones de la validación viven en un archivo. Un job puede sobrescribir cualquier clave (`--var params="backtest.n_origenes=8"`). `tests/test_config.py` falla si un notebook deja de usar una sección. |
| D11 | **Los nombres de recursos derivan de un parámetro** | `proyecto` en el Bicep, `catalog` / `managed_location` / `landing_url` / `alert_email` en el bundle. El correo de alerta real se informa al desplegar; el repositorio solo trae una dirección de ejemplo. |

## Series de tiempo

| # | Decisión | Por qué |
|---|---|---|
| D12 | **Escalera de modelos con comparación pareada** | ingenuo → ingenuo estacional → ETS / TSB → modelo global. Cada escalón debe ganarle al anterior con un IC95 de la diferencia de MASE por bootstrap de semanas; si no gana, se reporta tal cual. |
| D13 | **Origen móvil semanal, reentrenando todo en cada origen, horizontes 1, 7 y 28** | Una sola partición puede ser una semana favorable. El horizonte *h* agrupa los pasos 1…h del origen, lo que da muestra suficiente incluso a h = 1. |
| D14 | **MASE, WAPE, sesgo y RMSE; nunca MAPE ni sMAPE** | Con 25 % de ceros el MAPE no existe y el sMAPE vale 2 para cualquier pronóstico positivo cuando y = 0 (`tests/test_metricas.py` lo demuestra con números). |
| D15 | **Bootstrap por bloques de semanas** | Los días de una misma semana no son independientes; remuestrear días sueltos daría intervalos demasiado estrechos. |
| D16 | **Modelo global con *objetivo Tweedie*, calendario y promociones planificadas** | Un solo modelo para 720 series comparte información entre series intermitentes; Tweedie admite ceros. Las promociones y el calendario se conocen de antemano; ningún otro rasgo usa datos posteriores al origen. |
| D16b | **El aporte de cada variable se mide por ablación, no solo por importancia** | La ganancia de los árboles dice qué *usa* el modelo; reentrenar sin un grupo dice cuánto *vale*. Con 13 orígenes y error estándar entre orígenes (`tools/aporte_variables.py`): el nivel reciente y las promociones aportan de forma clara; la estacionalidad semanal solo a 28 días; feriados, intermitencia, identidad y ciclo de vida no se distinguen del cero. Ver el README. |
| D17 | **Anomalías con umbral por clase de demanda** | Con un único umbral el F1 fue 0,26: en demanda «a grumos» un pedido grande legítimo se confunde con un atípico, y en la intermitente un pico de 7 unidades no supera el umbral de las series suaves. El umbral por clase se elige con datos anteriores a 2025 y se evalúa en 2025. |
| D18 | **Cambio de régimen: razón contra el resto de la cadena** | Cancela la estacionalidad y la tendencia comunes. Cuando un grupo cae, el resto se encoge y los sanos parecen subir (efecto composicional, +7 a +11 % en las medidas). Excluir de la referencia a los grupos detectados se probó y se descartó: los cierres de tienda crean saltos espurios. La regla es simple: solo una **caída** relativa ≥ 15 % es cambio de régimen. |
| D19 | **CUSUM con h = 10** | Con h = 5 daba 38 % de falsas alarmas en 74 semanas de ruido puro (simulación); con h = 10 baja a 4 % y el retraso ante un salto grande es de aproximadamente una semana. |
| D20 | **Conformal y regresión por cuantiles se miden, no se presuponen** | La cobertura nominal del intervalo [p10, p90] es 80 %; la validación exige que los cuantiles de LightGBM queden dentro de ±5 puntos. La conformal sobrecubre en estos datos y se reporta sin condicionar la validación. |
| D21 | **Reconciliación evaluada, no asumida** | Bases ETS independientes en 1.072 nodos; se comparan bottom-up, top-down, MinT-shrink y la suma de las bases del modelo global. Tras reconciliar se recortan las bases a ≥ 0 y los agregados se recalculan como suma, así que la coherencia es exacta. Prophet se evalúa solo en los niveles agregados. |
| D22 | **Regla de reentrenamiento con tres señales** | Error frente a la validación previa, PSI de las entradas y *challenger* en sombra. Medido contra el quiebre inyectado: el error absoluto nunca se disparó (el modelo congelado solo empeoró ~6 % sobre su referencia), el PSI avisó a los 23 días y el challenger a los 9. |

## Infraestructura y operación

| # | Decisión | Por qué |
|---|---|---|
| D23 | **Bicep en un grupo de recursos propio** | El proyecto anterior se aprovisionó a mano. Aquí el RG, la cuenta ADLS Gen2, el Access Connector y ADF son código y se probaron con `what-if` y un despliegue real. |
| D24 | **Workspace existente, sin red nueva ni NAT gateway** | Un workspace nuevo con red administrada crea un NAT gateway. Se reutiliza uno que ya tiene conectividad segura de clúster y se trabaja en serverless. |
| D25 | **Sin claves de cuenta; roles de datos acotados al contenedor** | `Storage Blob Data Contributor` solo sobre el contenedor para el Access Connector y para ADF. |
| D26 | **`Storage Blob Delegator` a nivel de cuenta para el Access Connector** | Con las claves de cuenta deshabilitadas, Unity Catalog accede por SAS de delegación de usuario y debe generar esa clave, una acción de la cuenta. El rol no da lectura ni escritura de datos. Se descubrió porque la primera corrida falló con `Request for user delegation key is not authorized`. |
| D27 | **Un job por etapa y un orquestador con tareas Run Job** | Cada etapa se programa, reintenta y se permisa por separado. El orquestador conserva la ejecución de punta a punta con una sola acción, y ADF solo necesita `CAN_MANAGE_RUN` sobre él. |
| D28 | **ADF despliega el pipeline por REST** | El SDK antiguo de `az datafactory` descarta el tipo de la actividad `DatabricksJob`. |
| D29 | **Alerta por correo si falla el orquestador** | `email_notifications.on_failure` con una variable del bundle. |
| D30 | **Idioma de los nombres** | Lo operativo (jobs, etapas, tablas de resultados) va en español y el modelo de datos de negocio (`silver.sales`, `fact_demand_daily`, `sale_date`) en inglés, como el sistema fuente. Quedan restos de inglés en lo desplegado (`pl_tsdemand_ingest`, `tsdemand-orchestrator`, `forecast_*`, `load_log`); se detectaron al terminar y no se renombraron para no desalinear el código de la evidencia ejecutada (cambiarlos exige repetir la corrida de 100 minutos). |
