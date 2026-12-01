# Databricks notebook source
# MAGIC %md
# MAGIC ## 07 · Pronóstico probabilístico: cuantiles y cobertura
# MAGIC Dos formas de obtener p10 / p50 / p90 del modelo global: **regresión por cuantiles** (LightGBM con pérdida de cuantil) y **conformal prediction** (residuos normalizados con calibración móvil que solo usa orígenes ya observados).
# MAGIC Se miden la **cobertura real** del intervalo [p10, p90] contra la nominal y la **pérdida de pinball**. La conformal NO se presupone mejor: se mide.

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import pandas as pd
from tslib import probabilistico as pr, metrics as mt

bt = spark.table(f"{catalog}.gold.forecast_backtest").toPandas()
c = pr.conformal_movil(bt, "global", cfg["probabilistico"]["min_origenes_calibracion"])
cal = c.dropna(subset=["c10", "c90"])          # solo filas con calibración conformal disponible: comparación justa
nom = cfg["probabilistico"]["nivel_nominal"]
filas = []
for h in cfg["backtest"]["horizontes_reporte"]:
    s = cal[cal.h <= h]
    for nombre, (lo, med, hi) in {"cuantiles_lightgbm": ("q10", "q50", "q90"), "conformal": ("c10", "c50", "c90")}.items():
        filas.append(dict(horizonte=h, metodo=nombre, **pr.evaluar_intervalos(s, lo, hi, med, nom)))
ev = pd.DataFrame(filas)
ev["desvio_cobertura"] = ev.cobertura - ev.nominal
ev["dentro_de_tolerancia"] = ev.desvio_cobertura.abs() <= cfg["probabilistico"]["tolerancia_cobertura"]
spark.createDataFrame(ev).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_intervalos")
spark.createDataFrame(c[["origen", "sid", "d", "h", "y", "global", "q10", "q50", "q90", "c10", "c50", "c90"]].assign(origen=lambda d: d.origen.astype("datetime64[ns]"))) \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.forecast_intervalos")
display(ev.round(3))
