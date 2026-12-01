# Retail Demand Forecasting Lakehouse en Azure Databricks

[![CI](https://github.com/manuel-arguelles-ai/retail-demand-forecasting-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/manuel-arguelles-ai/retail-demand-forecasting-lakehouse/actions/workflows/ci.yml)

🇪🇸 **Español** · 🇺🇸 [English](README.en.md)

Un proyecto de **series de tiempo** de punta a punta para una cadena de tiendas: ingiere la demanda diaria (tienda × producto, tres años) con errores reales de captura, la limpia con reglas explícitas, **perfila cada serie** antes de modelarla, compara una **escalera de modelos** (ingenuo → ETS/TSB → LightGBM global) con validación de origen móvil, entrega **pronósticos con intervalos**, los **reconcilia en una jerarquía** de 1.072 nodos, **detecta anomalías y cambios de régimen** contra la verdad inyectada y cierra con **MLOps** (registro del modelo, monitoreo y regla de reentrenamiento). Todo corre como jobs, se despliega como código y cada cifra se verifica contra un cálculo independiente.

| | |
|---|---|
| **Datos** | **Sintéticos y reproducibles** (semilla fija, con la verdad conocida): 12 tiendas × 60 productos = 720 series, 1-ene-2023 → 31-dic-2025, 711.875 filas limpias, 25,2 % de ceros. Los fenómenos (tendencia, estacionalidad semanal y anual, feriados móviles, promociones, demanda intermitente, atípicos, un quiebre estructural, tiendas cerradas, productos nuevos, datos tardíos) están etiquetados en [`qa/verdad.json`](qa/verdad.json). La cadena es ficticia |
| **Pronóstico puntual** | MASE 0,745 del modelo global contra 0,986 del ingenuo y 0,816 de ETS a 7 días; la ventaja sobre ETS es **distinguible** (diferencia −0,071, IC95 [−0,078; −0,064]) en los tres horizontes. 26 orígenes semanales, 511.152 pronósticos a 28 días por modelo |
| **Intervalos** | Cobertura de [p10, p90] de **0,82** con cuantiles de LightGBM (nominal 0,80) y de 0,85 con *conformal prediction*, que sobrecubre |
| **Jerarquía** | Sumar el modelo global (*bottom-up*) da el mejor pronóstico en todos los niveles agregados (MASE 0,60 en el total contra 0,94 de ETS); reconciliar bases ETS con MinT **no** mejora los agregados. Se reporta tal cual |
| **Detección** | Cambio de régimen: 4 de 4 tiendas y 21 de 24 tiendas × categoría; anomalías puntuales: F1 0,93 en series suaves y **0,05 en las «a grumos»**, donde no se pueden detectar |
| **MLOps** | Modelo registrado en Unity Catalog con alias `champion`; la regla de reentrenamiento avisó a los **9 días** del quiebre inyectado, con el *challenger*; el error absoluto nunca se disparó |
| **Verificación** | **34 de 34 comprobaciones** dentro del job contra un oráculo en pandas, 70 reglas de contrato por fase sin violaciones y 49 pruebas offline en el CI |
| **Stack** | Azure Databricks (serverless) · Unity Catalog · Delta Lake · Auto Loader · PySpark · LightGBM · statsforecast · Prophet · MLflow · Lakeflow Jobs · Asset Bundles · ADLS Gen2 · Azure Data Factory · Bicep · GitHub Actions · Azure DevOps |
| **Ejecución** | 101 minutos de punta a punta, **disparados por Azure Data Factory** desde un catálogo vacío: un job orquestador y ocho jobs por etapa ([JSON con la duración de cada tarea](qa/evidencia/ejecucion_orquestador.json)). El backtest es el 73 % del tiempo |

![Escalera de modelos](docs/img/ts-escalera.png)

**Para verlo sin ejecutar nada:** las [34 comprobaciones](qa/evidencia/comparacion.txt), el [registro de la ejecución](qa/evidencia/ejecucion_orquestador.json), la [corrida de ADF](qa/evidencia/adf_run.json), las [tablas de resultados](qa/evidencia) en CSV y la sección de [limitaciones](#limitaciones).

## Contenido

[El problema](#el-problema) · [Arquitectura](#arquitectura) · [El pipeline](#el-pipeline-capa-por-capa) · [Perfilamiento de las series](#perfilamiento-de-las-series) · [Modelado](#modelado) · [Aporte de las variables](#aporte-de-las-variables) · [Intervalos](#pronósticos-con-intervalos) · [Jerarquía](#jerarquía-y-reconciliación) · [Anomalías y regímenes](#anomalías-y-cambios-de-régimen) · [MLOps](#mlops) · [Infraestructura](#infraestructura-aprovisionada) · [Evidencia en la interfaz](#evidencia-en-la-interfaz) · [Calidad de datos](#calidad-de-datos) · [Verificación](#verificación) · [Orquestación y CI/CD](#orquestación-y-cicd) · [Cómo ejecutarlo](#cómo-ejecutarlo) · [Limitaciones](#limitaciones)

## El problema

Una cadena de 12 tiendas en tres regiones (Norte, Centro, Sur) vende 60 productos de seis categorías. Cada día llega una fila por tienda y producto. El negocio quiere saber **cuánto se venderá en las próximas cuatro semanas**, con cuánta incertidumbre, si los números de las tiendas suman los de la región, y **cuándo el modelo dejó de servir**. Los archivos llegan así:

| Fuente | Filas | Qué trae mal |
|---|---:|---|
| `sales_initial` (1-ene-2023 → 31-oct-2025) | 665.484 | 2.651 duplicados exactos, la fecha en **dos formatos** (`2025-03-01` y `01/03/2025`), tienda inexistente (`T99`), unidades nulas o negativas |
| `sales_incremental` (1-nov → 31-dic-2025) | 57.606 | Lo mismo, más **3.311 correcciones** de filas ya cargadas y **datos tardíos** de fechas anteriores al corte |
| `stores`, `products`, `holidays` | 12 · 60 · 24 | Maestros con región, categoría y los feriados (uno móvil: Semana Santa) |

## Arquitectura

```mermaid
flowchart TB
    SRC["GitHub<br/>CSV sintéticos"] --> ADF["Azure Data Factory<br/>Copy + Databricks Job"]
    ADF --> L[("ADLS Gen2<br/>Volume externo landing")]
    L -- "Auto Loader" --> B[("Bronze<br/>todo texto")]
    B -- "reglas + MERGE" --> S[("Silver<br/>+ cuarentena")]
    S --> G[("Gold<br/>hecho diario")]
    G --> P["Perfilamiento<br/>ADI/CV², STL, ADF/KPSS"]
    G --> M["Escalera + origen móvil<br/>ETS · TSB · LightGBM"]
    M --> I["Intervalos<br/>cuantiles y conformal"]
    M --> J["Jerarquía · MinT<br/>Prophet agregado"]
    G --> A["Anomalías y regímenes"]
    M --> O["MLOps<br/>modelo en UC, PSI, regla"]
    G --> V{"Validación<br/>vs. oráculo"}
```

**Componentes desplegados** (diagrama editable en draw.io: [`docs/arquitectura/arquitectura.drawio`](docs/arquitectura/arquitectura.drawio)):

![Arquitectura de componentes](docs/img/arquitectura.png)

Una sola jerarquía en Unity Catalog (`tsdemand`): `landing` (Volume externo sobre ADLS), `bronze`, `silver`, `gold` y `ml` (modelo registrado `tsdemand.ml.demand_global_h28`).

## El pipeline, capa por capa

| Capa | Qué guarda | Regla principal |
|---|---|---|
| **Bronze** | Lo que llegó, **todo como texto**, vía Auto Loader | No interpreta: conserva fechas en dos formatos y valores sucios para poder auditar y reprocesar |
| **Silver** | Ventas, tiendas, productos y feriados con tipos | Reglas explícitas; lo inválido va a `silver.sales_quarantine` con su motivo. `MERGE` condicional por (fecha, tienda, producto) |
| **Gold** | `fact_demand_daily` (711.875 filas) con región, categoría y calendario, más las tablas de resultados (`ts_*`, `forecast_*`, `dq_resultados`, `validacion_resultados`) | Se reconstruye desde Silver |

### Qué pasa con cada dato malo

| Defecto | Lote inicial | Lote incremental | Destino |
|---|---:|---:|---|
| Duplicado exacto | 2.651 | 229 | Se descarta y se cuenta |
| Tienda desconocida | 1.325 | 114 | Cuarentena `tienda_desconocida` |
| Unidades negativas | 1.322 | 114 | Cuarentena `unidades_negativas` |
| Unidades nulas | 1.979 | 170 | Cuarentena `unidades_nulas` |
| Fecha en formato `dd/mm/aaaa` | — | — | Se normaliza a `date` |
| Corrección de una fila ya cargada | — | 3.311 | `MERGE` la **actualiza** |
| Fila nueva o dato tardío | 658.207 | 53.668 | `MERGE` la **inserta** |

Se verifica que **entrada = silver + cuarentena + duplicados** y, ante una segunda pasada del mismo lote, que el `MERGE` inserte **0** y actualice **0** filas (idempotencia).

**Un día sin fila no es un cero.** Significa tienda cerrada o producto aún no lanzado: inventar ceros contaminaría rezagos, promedios y escalas. El panel de series usa `NaN` y cada módulo decide qué hacer con él.

## Perfilamiento de las series

Antes de modelar se perfila lo que **es** una serie de demanda ([`05_perfilamiento`](notebooks/05_perfilamiento.py)):

![Descomposición de la serie total](docs/img/ts-descomposicion.png)

- **Clasificación de la demanda** (Syntetos-Boylan: ADI 1,32 y CV² 0,49): 303 series **suaves**, 153 **erráticas**, 119 **intermitentes** y 145 **«a grumos»** (intervalos largos entre ventas y pedidos de tamaño muy variable). La clasificación coincide con el oráculo y decide qué método sirve a cada serie.
- **Estacionariedad:** la serie total es **no estacionaria** (ADF p = 0,27; KPSS p = 0,01) y se vuelve estacionaria al diferenciar una vez (ADF p ≈ 0).
- **STL (periodo 7):** fuerza estacional 0,85 y fuerza de tendencia 0,88; autocorrelación 0,91 en el rezago 7. El quiebre del Sur es visible en la tendencia desde septiembre de 2025.
- **Huecos:** días esperados contra días con fila por serie y racha máxima sin fila (tiendas cerradas, lanzamientos), en `gold.ts_perfil_series`.

## Modelado

### Consideraciones de diseño

1. **Escalera de modelos con comparación pareada.** Cada escalón debe ganarle al anterior con un IC95 de la **diferencia** de MASE por bootstrap; si no gana, se reporta tal cual. Un modelo complejo solo se justifica contra el baseline más simple que lo supera.
2. **Origen móvil, nunca una sola partición.** 26 orígenes semanales (11-jun → 3-dic de 2025); en cada uno **se reentrena todo** con los datos hasta ese día y se pronostican los 28 siguientes. Horizontes reportados: 1, 7 y 28 (el horizonte *h* agrupa los pasos 1…h del origen). Una única partición puede ser una semana favorable.
3. **Sin fuga del futuro.** Ningún rasgo usa datos posteriores al origen. Solo se conocen de antemano el calendario y las **promociones planificadas**; los precios y las ventas futuras no se usan. Los orígenes de entrenamiento se alinean al corte y el objetivo debe haberse observado antes de él.
4. **Un día sin fila no es un cero** (ver arriba): los modelos estadísticos no admiten `NaN`, así que ahí el hueco se rellena con el mismo día de la semana anterior; el modelo global trabaja con los `NaN` sin rellenar.
5. **Comparación en filas comunes.** Las métricas se calculan solo sobre las filas que **todos** los modelos pueden pronosticar (los estadísticos necesitan historia desde el lanzamiento del producto), para que ninguno gane por tener menos casos difíciles.
6. **Sin parámetros en el código.** Orígenes, horizontes, hiperparámetros, cortes ADI/CV² y umbrales viven en [`config/parametros.yaml`](config/parametros.yaml); un job puede sobrescribir cualquier clave. No hay búsqueda de hiperparámetros.

### Los modelos

| Modelo | Qué es |
|---|---|
| **Ingenuo** | El último valor observado |
| **Ingenuo estacional** | El valor del mismo día de la semana anterior (periodo 7) |
| **ETS** | `AutoETS` de statsforecast, estacional de periodo 7, uno por serie |
| **TSB** | Teunter-Syntetos-Babai (α = 0,2), pensado para demanda intermitente |
| **LightGBM global** | **Un solo modelo para las 720 series**: 250 árboles, tasa 0,06, 63 hojas, mínimo 60 filas por hoja, submuestreo 0,8, **objetivo Tweedie** (potencia 1,3), predicciones recortadas a ≥ 0 |

**Por qué un modelo global con objetivo Tweedie.** Un modelo por serie tiene muy pocos datos en las series intermitentes (muchos ceros); uno global **comparte información** entre series parecidas y usa las características de cada una para distinguirlas. La distribución Tweedie admite ceros exactos y valores positivos asimétricos, y con enlace logarítmico respeta que la demanda no es negativa.

**Cómo se arma el entrenamiento (horizonte directo).** Cada fila es una terna (serie, origen τ, horizonte *h*) con las características calculadas **solo hasta τ**, y el objetivo es la venta del día τ + *h*. El horizonte entra como una variable más, así un único modelo pronostica 1…28 días sin pronosticar recursivamente (que acumularía error). Se usan los orígenes semanales de las últimas 130 semanas, 13 horizontes de entrenamiento (1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 21, 25 y 28) y orígenes con al menos 120 días de historia.

### Las 21 variables

| Grupo | Variables | Qué miden |
|---|---|---|
| **Nivel reciente** | `m7`, `m28`, `m91`, `ultima`, `tendencia` | Promedio de ventas en los últimos 7, 28 y 91 días, último valor y cociente `m7 / m91` |
| **Intermitencia y variabilidad** | `sd28`, `z28`, `recencia` | Desvío de 28 días, proporción de ceros y días desde la última venta |
| **Estacionalidad semanal** | `mismo_dow`, `dow` | Promedio de las últimas cuatro semanas en el mismo día de la semana y el propio día |
| **Estacionalidad anual** | `anual`, `doy_sin`, `doy_cos` | Valor de hace un año y el día del año como seno y coseno |
| **Feriados** | `feriado` | Día feriado (incluye la Semana Santa, que se mueve) |
| **Promociones** | `promo`, `promo28` | Promoción planificada para el día objetivo y proporción de días con promoción recientes |
| **Ciclo de vida** | `edad` | Días desde el lanzamiento: lo que distingue a un producto nuevo (*cold start*) |
| **Identidad** | `store`, `cat`, `reg` | Tienda, categoría y región como variables categóricas |
| **Horizonte** | `h` | Cuántos días hacia adelante se pronostica |

## Aporte de las variables

Hay dos preguntas distintas y se responden por separado ([`tools/aporte_variables.py`](tools/aporte_variables.py), sobre 13 de los 26 orígenes):

- **Importancia por ganancia:** cuánto **usa** el modelo cada variable al partir los árboles.
- **Ablación por grupo:** cuánto **empeora** el MASE si se **reentrena sin** ese grupo. Es la medida de aporte real: una variable puede tener mucha ganancia y aportar poco porque otra la sustituye.

![Aporte de las variables](docs/img/ts-aporte-variables.png)

| Grupo (empeoramiento del MASE al quitarlo) | h = 1 | h = 7 | h = 28 |
|---|---:|---:|---:|
| **Nivel reciente** | **+0,026** | **+0,031** | **+0,027** |
| **Promociones** | **+0,016** | **+0,015** | **+0,015** |
| **Estacionalidad anual** | **+0,004** | **+0,005** | **+0,010** |
| Estacionalidad semanal | −0,001 | *−0,002* | **+0,023** |
| Ciclo de vida del producto | +0,008 | +0,009 | +0,009 |
| Identidad (tienda, categoría, región) | +0,003 | +0,005 | +0,005 |
| Feriados | −0,001 | +0,002 | +0,001 |
| Intermitencia y variabilidad | +0,000 | +0,001 | +0,001 |

(En negrita, los efectos cuyo IC95 entre orígenes no incluye el cero y mejoran el modelo; en cursiva, el único cuyo IC95 queda apenas por debajo de cero. Los intervalos completos están en [`qa/evidencia/aporte_variables.json`](qa/evidencia/aporte_variables.json).)

**Cómo leerlo, sin sobreinterpretar:**

- **El nivel reciente lo explica casi todo.** `m91` y `m28` suman el 82 % de la ganancia y quitar el grupo es lo que más empeora el pronóstico. Es lo esperable: en estas series la mejor predicción de mañana es el nivel de las últimas semanas.
- **Las promociones aportan de forma clara** (+0,015 a +0,016 de MASE en los tres horizontes). Son la única información externa conocida de antemano que cambia el pronóstico; el generador les asigna un efecto multiplicativo de 1,6.
- **La estacionalidad semanal solo ayuda a 28 días** (+0,023). A 1 día quitarla no empeora (−0,001, indistinguible del cero) y a 7 días mejora marginalmente (−0,002, IC95 apenas por debajo de cero). Una hipótesis, que **no se verificó**: por serie, la señal del día de la semana es débil frente al ruido (el ingenuo estacional no le gana al ingenuo; ver la tabla de abajo), aunque en el total de la cadena es fuerte (fuerza estacional 0,85).
- **La estacionalidad anual ayuda en los tres horizontes y más a 28 días** (+0,010). El calendario de feriados, el grupo de intermitencia, la identidad de la tienda y el ciclo de vida **no se distinguen del cero** con 13 orígenes (el del ciclo de vida, +0,009, tiene un intervalo muy ancho): el resto de rasgos ya contiene esa información o el efecto es pequeño para esta muestra.
- **El orden de magnitud importa.** Ningún grupo mueve el MASE más de unos 0,03, mientras que cambiar de ETS al modelo global lo mueve 0,07. El valor del modelo global está en conjunto y no en una variable estrella.

## Resultados del pronóstico puntual

MASE (menor es mejor; 1 = igual que el ingenuo estacional en la muestra de entrenamiento) con IC95 por bootstrap de bloques de semanas; WAPE y sesgo en la misma muestra:

| Horizonte | Modelo | MASE [IC95] | WAPE | Sesgo |
|---|---|---|---:|---:|
| **h = 7** | Ingenuo | 0,986 [0,932; 1,044] | 0,497 | −0,072 |
| | Ingenuo estacional | 0,990 [0,938; 1,045] | 0,499 | 0,017 |
| | ETS | 0,816 [0,784; 0,851] | 0,399 | 0,050 |
| | TSB | 0,824 [0,783; 0,868] | 0,405 | −0,014 |
| | **LightGBM global** | **0,745 [0,711; 0,781]** | **0,356** | −0,003 |
| **h = 28** | ETS | 0,829 [0,795; 0,864] | 0,418 | 0,072 |
| | **LightGBM global** | **0,745 [0,711; 0,781]** | **0,365** | 0,015 |

[Tabla completa](qa/evidencia/ts_metricas.csv) (h = 1, 7 y 28) y [comparaciones pareadas](qa/evidencia/ts_escalera.csv). Lo que dicen:

- **El modelo global le gana a ETS y a TSB en los tres horizontes**, con diferencias de MASE de −0,067 a −0,084 y IC95 por debajo de cero. La validación del job **falla** si esto deja de cumplirse.
- **ETS vs. ingenuo estacional:** mejora de 0,16 a 0,17, claramente distinguible. **TSB vs. ETS:** distinguible solo a h = 1; a 7 y 28 días no se separan.
- **El ingenuo estacional no le gana al ingenuo** (diferencia de +0,003 a +0,028): por serie la estacionalidad semanal es débil frente al ruido.
- **El sesgo del modelo global es casi cero** (−0,003 a 0,015); ETS sobrepronostica entre 5 y 7 %.

**Por qué no MAPE ni sMAPE.** Con 25,2 % de ceros el MAPE no existe (división por cero) y el sMAPE vale 2 para **cualquier** pronóstico positivo cuando el real es 0 ([`tests/test_metricas.py`](tests/test_metricas.py) lo demuestra con números). Las métricas son **MASE** (error escalado por el ingenuo estacional dentro de la muestra, comparable entre series de volumen distinto), **WAPE** (error total sobre ventas totales), **sesgo** y **RMSE**; para intervalos, **pinball** y cobertura.

**Reproducibilidad.** El backtest local (en una Mac) y el del clúster dan las **mismas cifras hasta el tercer decimal**, que es lo que se espera de una semilla fija.

## Pronósticos con intervalos

![Pronóstico a 28 días con incertidumbre](docs/img/ts-pronostico-intervalos.png)

Dos métodos para el intervalo [p10, p90] (cobertura nominal 0,80):

- **Regresión por cuantiles** (LightGBM): tres modelos con objetivo de cuantil 0,1, 0,5 y 0,9 sobre las mismas variables; se evita el cruce de cuantiles con un máximo acumulado.
- **Conformal prediction** (*split*, con calibración móvil): en cada origen solo se usan residuos de orígenes **anteriores** cuyo objetivo ya se había observado; los residuos con signo se normalizan por la escala de cada serie y se calculan cuantiles por tramo de horizonte.

![Cobertura](docs/img/ts-cobertura.png)

| Horizonte | Método | Cobertura | Ancho medio | Pinball p50 |
|---|---|---:|---:|---:|
| 7 | Cuantiles LightGBM | **0,823** | 8,8 | 1,464 |
| 7 | Conformal | 0,852 | 9,7 | 1,530 |
| 28 | Cuantiles LightGBM | **0,819** | 8,8 | 1,463 |
| 28 | Conformal | 0,851 | 9,6 | 1,519 |

Los cuantiles quedan dentro de la tolerancia (±0,05) y la validación del job lo exige. **La conformal sobrecubre** (0,85) y sus intervalos son un 9 % más anchos sin mejor pinball; la garantía de cobertura es marginal y aproximada, y con demanda discreta e intermitente se mide en lugar de suponerse. Se reporta sin condicionar la validación.

## Jerarquía y reconciliación

Los pronósticos de las 720 series base deben sumar los de tienda, región, categoría y total. La jerarquía agrupada tiene **1.072 nodos** en nueve niveles; se evalúan en seis orígenes y dos horizontes (7 y 28) cinco enfoques:

![Reconciliación jerárquica](docs/img/ts-jerarquia.png)

| Nivel (MASE medio por nodo) | ETS sin reconciliar | Bottom-up ETS | Top-down | MinT-shrink | **Bottom-up del global** | Prophet |
|---|---:|---:|---:|---:|---:|---:|
| Total (1 nodo) | 0,94 | 1,80 | 0,94 | 1,26 | **0,60** | 1,41 |
| Región (3) | 0,99 | 1,45 | 1,15 | 1,13 | **0,69** | 1,46 |
| Categoría (6) | 0,96 | 1,30 | 0,91 | 1,05 | **0,71** | 1,21 |
| Tienda (12) | 0,95 | 1,18 | 1,00 | 0,99 | **0,68** | — |
| Base: tienda × producto (720) | 1,25 | 1,25 | 1,17 | 1,22 | **1,08** | — |

(Este MASE promedia por nodo con la escala de cada nodo y no es comparable con la tabla del pronóstico puntual, que es el MASE sobre todas las filas.) **Hallazgos, incluidos los incómodos:**

- **Reconciliar con MinT no mejora los agregados cuando las bases son ETS** (total 1,26 contra 0,94 sin reconciliar): el error de las 720 bases ruidosas se propaga hacia arriba. Sí mejora ligeramente la base (1,22 contra 1,25) y tienda × categoría.
- **Sumar el modelo global (*bottom-up*) gana en todos los niveles** y es coherente por construcción: el mejor resultado del proyecto en la jerarquía no viene de una técnica de reconciliación sino de un mejor modelo base.
- **Prophet pierde frente a ETS en los niveles agregados** donde se evalúa (total, región y categoría); solo se corre ahí porque ajustarlo a 720 series diarias no se justifica.
- **Coherencia exacta:** tras reconciliar se recortan las bases a ≥ 0 y los agregados se recalculan como suma, de modo que la suma de las tiendas es el total sin diferencia (`coherencia_mint_max_dif = 0`).

## Anomalías y cambios de régimen

El generador conoce los eventos inyectados, así que aquí **precisión y recall sí aplican** (a diferencia del pronóstico puntual): son clasificación de eventos.

![Cambio de régimen y anomalías](docs/img/ts-regimen-anomalias.png)

**Anomalías puntuales** (residuo robusto contra la mediana del mismo día de la semana de las 8 semanas previas, con **un umbral por clase de demanda** elegido con datos anteriores a 2025 y evaluado en 2025):

| Clase | Umbral | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|
| Suave | 8 | 0,96 | 0,89 | **0,93** |
| Intermitente | 4 | 0,70 | 0,90 | 0,79 |
| Errática | 15 | 0,59 | 0,26 | 0,36 |
| **A grumos** | 30 | 0,03 | 0,07 | **0,05** |
| Todas (agregado) | | 0,43 | 0,62 | 0,50 |

Con un único umbral para todas las series el F1 fue 0,26: en demanda «a grumos» un pedido grande legítimo se confunde con un atípico, y en la intermitente un pico de 7 unidades no supera el umbral de las series suaves. **En las «a grumos» el atípico no se puede separar de la variación normal**; esto es una limitación del problema, no del umbral.

**Cambio de régimen.** Se inyectó una caída de 30 % del nivel en la región Sur el 1-sep-2025 (competidora que abre). El detector compara cada tienda o tienda × categoría con el **resto de la cadena** (así cancela la estacionalidad y la tendencia comunes), aplica segmentación binaria y CUSUM, y **solo considera cambio una caída relativa ≥ 15 %**: cuando un grupo cae, el resto se encoge y los sanos parecen subir (efecto composicional), y excluirlos de la referencia creaba falsos saltos con los cierres de tienda.

| Nivel | Grupos | Positivos reales | Detectados | Falsos positivos | Precisión | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Tienda | 12 | 4 | 4 | 0 | 1,00 | 1,00 |
| Tienda × categoría | 72 | 24 | 21 | 1 | 0,95 | 0,88 |

El CUSUM en línea (h = 10, elegido por simulación: con h = 5 daba 38 % de falsas alarmas en ruido puro y con h = 10 un 4 %) detecta los cuatro cambios por tienda con un retraso medio de **2 semanas**.

## MLOps

![Modelo congelado frente a reentrenado](docs/img/ts-monitoreo.png)

- **Registro:** el modelo global se registra en Unity Catalog como `tsdemand.ml.demand_global_h28` con el alias `champion` ([captura](#evidencia-en-la-interfaz)).
- **Degradación:** un modelo **congelado** (entrenado una vez y no tocado, como uno puesto en producción) se compara con el reentrenado cada semana. En el Sur, justo tras el quiebre, el congelado tiene un MASE de 0,90 contra 0,68 del reentrenado; la brecha se cierra a unos 0,03 porque las variables de nivel reciente se adaptan sin reentrenar. En el Norte (sin quiebre) la diferencia es pequeña y estable.
- **Regla de reentrenamiento con tres señales** (cada una durante dos orígenes consecutivos): MASE móvil > 1,15 × el de validación previa, PSI de alguna variable monitoreada > 0,25, o el *challenger* reentrenado supera al modelo en servicio por > 15 %. Medida contra el quiebre inyectado:

| Señal | Cuándo avisó (quiebre = 1-sep) | Comentario |
|---|---|---|
| *Challenger* en sombra | **a los 9 días** (10-sep) | La más temprana |
| PSI de las entradas | a los 23 días (24-sep) | Avisa antes que el error, pero también salta ante cambios que no dañan al modelo |
| Error absoluto | **nunca** | El modelo congelado solo empeoró ~6 % sobre su referencia: la señal tradicional estaba ciega |

## Infraestructura aprovisionada

Todo en un grupo de recursos propio, desplegado con **Bicep** ([`infra/bicep`](infra/bicep)): cuenta ADLS Gen2 con un contenedor, Access Connector, Azure Data Factory y los roles. Se reutiliza un workspace de Azure Databricks existente: **sin red nueva ni NAT gateway**, todo en serverless.

![Recursos en Azure](docs/img/ui-recursos-azure.png)

- **Mínimo privilegio:** sin claves de cuenta; `Storage Blob Data Contributor` solo sobre el contenedor para el Access Connector y para la identidad de ADF. El Access Connector tiene además `Storage Blob Delegator` a nivel de cuenta, necesario para que Unity Catalog genere SAS de delegación cuando las claves están deshabilitadas (no da lectura ni escritura de datos).
- **ADF** solo puede ejecutar el job orquestador (`CAN_MANAGE_RUN`) y escribir en el contenedor.
- **Unity Catalog:** credencial de almacenamiento y ubicación externa sobre el contenedor; el landing es un Volume externo.

## Evidencia en la interfaz

Capturas del despliegue real en Azure, recortadas para no mostrar cuentas ni proyectos ajenos. El pipeline es un **job orquestador** que ejecuta ocho **jobs por etapa**.

**Orquestador:** las 10 etapas en orden, cada una ejecutando un job hijo, con su duración.

![Orquestador](docs/img/ui-00-orquestador.png)

**Etapa 1 · ingesta inicial:** catálogo, Bronze con Auto Loader, Silver con reglas y MERGE, y Gold.

![Ingesta inicial](docs/img/ui-01-ingesta-inicial.png)

**Etapa 2 · calidad de datos:** constraints de Delta, evaluación de los contratos, perfilamiento y deriva (se ejecuta dos veces: tras la carga inicial y tras la incremental).

![Calidad](docs/img/ui-02-calidad.png)

**Etapa 3 · ingesta incremental:** el lote nuevo con `MERGE` y una segunda pasada que no debe insertar ni actualizar nada.

![Ingesta incremental](docs/img/ui-03-ingesta-incremental.png)

**Etapa 4 · perfilamiento de series.**

![Perfilamiento](docs/img/ui-04-perfilamiento.png)

**Etapa 5 · modelado:** el backtest de 26 orígenes (1 h 12 min) y los intervalos probabilísticos.

![Modelado](docs/img/ui-05-modelado.png)

**Etapa 6 · jerarquía:** ETS, Prophet y reconciliación en 1.072 nodos.

![Jerarquía](docs/img/ui-06-jerarquia.png)

**Etapa 7 · anomalías, regímenes y MLOps.**

![Régimen y MLOps](docs/img/ui-07-regimen-mlops.png)

**Etapa 8 · validación:** compara todo contra el oráculo y hace fallar el job si algo no cuadra.

![Validación](docs/img/ui-08-validacion.png)

**Azure Data Factory:** copia en paralelo los archivos al landing y, al terminar, dispara el job orquestador. La corrida de referencia duró 102 min 40 s.

![Corrida de ADF](docs/img/ui-adf-ejecucion.png)

**Unity Catalog:** el landing como Volume externo, la tabla Gold y el modelo registrado (versión 2 con el alias `champion`; la 1 es de una corrida de prueba anterior).

![Volume del landing](docs/img/ui-volumen-landing.png)
![Tabla gold.fact_demand_daily](docs/img/ui-catalogo.png)
![Modelo demand_global_h28](docs/img/ui-modelo.png)

## Calidad de datos

La calidad se controla en capas, de la más preventiva a la más descriptiva (detalle y comparativa de herramientas en [`docs/CALIDAD.md`](docs/CALIDAD.md)):

| Capa | Qué hace | Si falla |
|---|---|---|
| **Reglas de limpieza** | Cuatro reglas explícitas en Silver (más los duplicados exactos). | Lo inválido va a cuarentena con su motivo. |
| **Contratos de datos** ([`contracts/`](contracts)) | Cada tabla declara columnas, tipos, rangos, valores permitidos, llave y reglas (subconjunto de ODCS v3). | Un cambio de contrato es un cambio de código. |
| **Constraints de Delta** | `NOT NULL` y `CHECK` derivados del contrato. | El motor **rechaza** la escritura inválida. |
| **Evaluación del contrato** | 70 reglas por fase, fila por fila, en Silver y Gold → `gold.dq_resultados`: 0 violaciones. | El job falla. |
| **Perfilamiento y deriva** | Estadísticas del lote crudo y comparación entre lotes. | Alerta; no detiene. |
| **Perfilamiento de series** | Huecos, ceros, ADI/CV², estacionariedad y STL. | Informa; se verifica contra el oráculo. |

**Idempotencia.** El `MERGE` condicional hace que reprocesar un lote inserte 0 y actualice 0 filas (comprobado en la segunda pasada), Auto Loader recuerda los archivos ya cargados y los resultados de calidad reemplazan los de su fase: repetir un paso no duplica nada. Además, la validación intenta insertar una cantidad negativa y exige que Delta la rechace por el constraint.

## Verificación

[`qa/oraculo.py`](qa/oraculo.py) recalcula las cifras de control **solo con pandas, leyendo los CSV crudos**, sin compartir código con los notebooks. El notebook [`98_validacion`](notebooks/98_validacion.py) compara **34 cifras** (9 tras la carga inicial y 25 tras la incremental) y falla el job si una difiere: conteos por regla de cuarentena, filas por capa, `MERGE` insertadas y actualizadas, segunda pasada en cero, unidades por región y categoría, clasificación ADI/CV² de las 720 series, proporción de ceros, y condiciones de series de tiempo (el modelo global mejora a ETS con IC95, cobertura de los cuantiles dentro de la tolerancia, F1 y recall mínimos de la detección).

Además, el CI comprueba en cada cambio, con 49 pruebas offline, que:

- los datos se regeneran idénticos con la semilla fija y el oráculo reproduce `qa/esperado.json`;
- los contratos son válidos, los cumple lo que produce el oráculo y un dato corrupto **sí** los viola (`tests/test_contratos.py`);
- las métricas coinciden con cálculos a mano y demuestran por qué no se usa sMAPE;
- la reconciliación es coherente y los detectores y la regla de reentrenamiento se comportan como se documenta;
- los notebooks son Python válido, el bundle es coherente y todas las secciones de `parametros.yaml` se usan.

## Orquestación y CI/CD

- **Un job por etapa y un orquestador** ([`databricks.yml`](databricks.yml), Asset Bundle, todo en serverless con dependencias fijadas). Cada etapa se programa, reintenta y se permisa por separado; el orquestador las encadena con tareas *Run Job*:

```mermaid
flowchart LR
    A["1 · ingesta inicial"] --> Q1["2 · calidad<br/>(tras_initial)"] --> V1{"3 · validación<br/>(tras_initial)"}
    V1 --> B["4 · ingesta incremental<br/>+ segunda pasada"] --> Q2["5 · calidad<br/>(tras_incremental)"] --> P["6 · perfilamiento"] --> M["7 · modelado"]
    M --> J["8 · jerarquía"]
    M --> R["9 · anomalías, régimen y MLOps"]
    J --> V2{"10 · validación<br/>(tras_incremental)"}
    R --> V2
    M --> V2
```

  El modelado es su propio job porque en producción el reentrenamiento tiene una cadencia distinta a la de la ingesta; aquí se encadena para que una sola ejecución deje todo verificado.
- **Alerta:** si el orquestador falla, Databricks envía un correo a la dirección indicada en la variable `alert_email` (el repositorio solo trae `alertas@example.com`; cada despliegue informa la suya).
- **GitHub Actions:** [CI](.github/workflows/ci.yml) (pruebas offline, sin Spark ni workspace) y [despliegue](.github/workflows/deploy.yml) con service principal (se omite sin secretos).
- **Azure DevOps:** [`azure-pipelines.yml`](azure-pipelines.yml) con el mismo flujo y un entorno con aprobación. **Es un ejemplo y no se ha ejecutado.**
- **Azure Data Factory:** [`infra/adf`](infra/adf) define el pipeline `pl_tsdemand_ingest`: copia los CSV desde la URL del repositorio al contenedor y dispara el orquestador con la actividad nativa de Databricks. Se despliega por REST (`infra/desplegar_adf.sh`) porque la CLI de `az` descarta el tipo de esa actividad.

## Cómo ejecutarlo

Requisitos: Python 3.12 para lo local; para el despliegue, un workspace de Azure Databricks con Unity Catalog y Databricks CLI ≥ 0.288.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas pytest pyyaml scipy statsmodels pyarrow
pytest -q                                   # 49 pruebas offline
python data/generar.py                      # (opcional) regenera los CSV y la verdad; ya están en data/landing

export DATABRICKS_BUNDLE_ENGINE=direct
databricks bundle validate -t prod --var managed_location=abfss://... --var landing_url=abfss://... --var alert_email=<correo>
databricks bundle deploy   -t prod <mismas --var>
databricks bundle run      -t prod ts_orchestrator <mismas --var>
```

Guía paso a paso (Bicep, Unity Catalog, ADF, repetir la corrida y diagnóstico): [`docs/EJECUCION.md`](docs/EJECUCION.md). Decisiones de diseño: [`docs/DISENO.md`](docs/DISENO.md). Todo valor numérico es un parámetro en [`config/parametros.yaml`](config/parametros.yaml).

## Limitaciones

- **Datos sintéticos.** La dinámica, las promociones y los quiebres son simulados. Sirven para demostrar el método y **verificarlo contra una verdad conocida**, no para afirmar nada sobre una cadena real. Con datos reales solo se mediría el acuerdo con otro método.
- **Un solo quiebre inyectado.** La detección de régimen (4/4 tiendas y 21/24 tienda × categoría) y los umbrales de anomalías, del régimen y de la regla de reentrenamiento se calibraron **mirando estos datos**; con una sola ruptura no se sabe cómo generalizan.
- **Las anomalías en demanda «a grumos» no se detectan** (F1 0,05) y en las erráticas el recall es de 0,26. Las series con menos de dos ventas no tienen clase y producen falsos positivos.
- **La reconciliación MinT no ayudó** a los agregados con bases ETS; el beneficio vino de sumar un mejor modelo base. **Prophet pierde** frente a ETS donde se evaluó.
- **La conformal sobrecubre** (0,85 para un 0,80 nominal).
- **La señal de error absoluto del monitoreo estuvo ciega** ante el quiebre; las que funcionaron (*challenger* y PSI) tienen su propio costo (reentrenar en sombra y falsas alarmas ante cambios inocuos).
- **El aporte de variables** se mide con 13 orígenes y un solo reentrenamiento por grupo; los grupos correlacionados se sustituyen entre sí y por eso el aporte de uno puede subestimarse. La hipótesis sobre la estacionalidad semanal a corto plazo no se verificó.
- **Costo de cómputo.** El backtest tarda 74 minutos en serverless (73 % de la corrida) porque reentrena todo en 26 orígenes y ajusta unos 18.700 ETS; es el precio de una validación honesta y no hay una versión acelerada.
- **Sin comparación de *cold start*.** El modelo global usa la edad del producto, pero no se comparó contra un baseline específico para los 8 productos nuevos.
- **Nombres.** Lo operativo está en español y el modelo de datos de negocio (`silver.sales`, `fact_demand_daily`, `sale_date`) en inglés, como el sistema fuente; pero hay restos de inglés en lo desplegado (`pl_tsdemand_ingest`, `tsdemand-orchestrator`, `forecast_*`, `load_log`). No se renombraron para que el código coincida exactamente con lo ejecutado y con las capturas.
- **Alerta por correo:** está configurada, pero no se verificó la recepción del correo.
- **Capturas del contenedor de ADLS:** el portal lista los blobs con la identidad del usuario, que aquí no tiene un rol de datos sobre la cuenta (a propósito: no se asignó para tomar una captura). El contenido del landing se muestra desde Unity Catalog.
- **Siguientes pasos:** un baseline para productos nuevos, variables exógenas reales (clima, precios de la competencia), reconciliación MinT sobre el modelo global y una prueba del despliegue en Azure DevOps.

## Licencia y autoría

MIT. Diseño y código de Manuel Argüelles. Los patrones (medallion con MERGE, contratos de datos, validación contra un oráculo, orquestación con jobs y Asset Bundles) siguen los de [wind-farm-lakehouse-databricks](https://github.com/manuel-arguelles-ai/wind-farm-lakehouse-databricks), el proyecto hermano de datos de energía.
