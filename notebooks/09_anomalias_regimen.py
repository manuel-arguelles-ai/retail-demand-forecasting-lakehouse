# Databricks notebook source
# MAGIC %md
# MAGIC ## 09 · Anomalías puntuales y cambios de régimen, evaluados contra la verdad del generador
# MAGIC Precisión y recall **sí** aplican aquí: es clasificación de eventos y `qa/verdad.json` conoce cada evento inyectado.
# MAGIC - **Anomalías**: z robusto (mediana y MAD del mismo día de la semana en las últimas `anomalias.semanas_referencia` semanas) con umbral **por clase de demanda**, elegido con datos anteriores a `anomalias.calibracion_hasta` y evaluado después.
# MAGIC - **Cambio de régimen**: razón «grupo ÷ resto de la cadena» (cancela estacionalidad y tendencia comunes) + segmentación binaria; CUSUM para el retraso de un monitor en línea.

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import json, numpy as np, pandas as pd
from tslib import anomalias as A, perfil
from tslib.panel import construir

fh = spark.table(f"{catalog}.gold.fact_demand_daily").toPandas()
P = construir(fh, spark.table(f"{catalog}.silver.stores").toPandas(), spark.table(f"{catalog}.silver.products").toPandas(),
              spark.table(f"{catalog}.silver.holidays").toPandas().fecha, str(fh.sale_date.min())[:10], cfg["backtest"]["fin_datos"])
V = json.loads((RAIZ / "qa" / "verdad.json").read_text())
clave = {(r.store_id, r.sku_id): i for i, r in enumerate(P.series.itertuples())}
verdad = np.zeros(P.Y.shape, bool)
for o in V["atipicos"]:
    i = clave.get((o["store_id"], o["sku_id"]))
    if i is not None:
        verdad[i, P.idx(o["fecha"])] = True
verdad &= ~np.isnan(P.Y)           # un atípico cuya fila fue a cuarentena no es detectable: no cuenta en el denominador

# COMMAND ----------
an = cfg["anomalias"]
corte = P.idx(an["calibracion_hasta"])
clases = perfil.clasificar_adi_cv2(P.Y, hasta=corte).clase.to_numpy()          # la clase usa solo datos anteriores a la evaluación
cal = np.broadcast_to((np.arange(P.Y.shape[1]) < corte)[None, :], P.Y.shape) & (np.arange(P.Y.shape[1])[None, :] >= 60)
tabla = A.elegir_umbral_por_clase(P.Y, verdad, clases, cal, tuple(an["umbrales_candidatos"]))
um = dict(zip(tabla.clase, tabla.umbral)); um_defecto = float(max(um.values()))   # series sin historia suficiente: el umbral más conservador
z = np.nan_to_num(A.puntaje_z(P.Y, an["semanas_referencia"]), nan=0.0)
det = np.zeros(P.Y.shape, bool)
for c in set(clases):
    det[clases == c] = (z > um.get(c, um_defecto))[clases == c]
ev = np.broadcast_to((np.arange(P.Y.shape[1]) >= corte)[None, :], P.Y.shape)
filas = [dict(clase="TODAS", umbral=np.nan, **A.pr_f1(det, verdad, ev))]
for c in sorted(set(clases)):
    m = np.broadcast_to((clases == c)[:, None], P.Y.shape) & ev
    filas.append(dict(clase=c, umbral=um.get(c, um_defecto), **A.pr_f1(det, verdad, m)))
an_ev = pd.DataFrame(filas)
spark.createDataFrame(an_ev).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_anomalias")
display(an_ev.round(3))

# COMMAND ----------
rg = cfg["regimen"]
q = pd.Timestamp(V["quiebre_estructural"]["fecha"]); sem_q = (q - P.fechas[0]).days // 7
filas = []
for nivel, cols in {"tienda": "store_id", "tienda_categoria": ["store_id", "categoria"]}.items():
    gr = P.series.groupby(cols).indices
    r = A.detectar_regimen(P.Y, gr, rg["penalizacion"], desde=rg["desde_semana"], umbral_cambio=rg["umbral_cambio"])
    reg = {k: P.series.region.iloc[i[0]] for k, i in gr.items()}
    pos = pd.Series({k: reg[k] == V["quiebre_estructural"]["region"] for k in gr})
    det_r = (r.veredicto == "caida") & ((r.semana_corte.astype(float) - sem_q).abs() <= rg["tolerancia_semanas"])
    tp, fp, fn = int((pos & det_r).sum()), int(((~pos) & (r.veredicto == "caida")).sum()), int((pos & ~det_r).sum())
    # retraso de un monitor en línea (CUSUM): semanas entre el quiebre y la primera alarma
    ret = []
    for k, idx in gr.items():
        if pos[k]:
            g = np.zeros(P.n_series, bool); g[idx] = True
            x = A.razon_vs_resto(P.Y, g)[rg["desde_semana"]:]
            i = A.cusum_en_linea(x, rg["cusum_semanas_referencia"], rg["cusum_k"], rg["cusum_h"])
            if i is not None:
                ret.append(rg["desde_semana"] + i - sem_q)
    filas.append(dict(nivel=nivel, grupos=len(gr), positivos=int(pos.sum()), tp=tp, fp=fp, fn=fn, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                      cambio_relativo_medio=float(r[pos].cambio_relativo.astype(float).mean()), cusum_detectados=len(ret),
                      cusum_retraso_semanas=float(np.mean(ret)) if ret else np.nan))
rg_ev = pd.DataFrame(filas)
spark.createDataFrame(rg_ev).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_regimen")
display(rg_ev.round(3))
