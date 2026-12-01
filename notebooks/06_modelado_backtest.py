# Databricks notebook source
# MAGIC %md
# MAGIC ## 06 · Escalera de modelos y validación de origen móvil
# MAGIC **Escalera**: ingenuo → ingenuo estacional → ETS (`statsforecast`) y TSB (demanda intermitente) → modelo global (LightGBM con rezagos, medias móviles, calendario y promociones planificadas).
# MAGIC Cada escalón debe justificar su complejidad: se compara **de a pares** con un IC95 por bootstrap de semanas.
# MAGIC
# MAGIC **Origen móvil**: en cada origen se reentrena TODO con datos hasta ese día y se pronostican los siguientes `backtest.horizonte` días. Horizontes reportados: 1, 7 y 28 (el horizonte *h* agrupa los pasos 1…h).
# MAGIC **Métricas** (por qué no MAPE ni sMAPE: ver `src/tslib/metrics.py`): MASE (escalada con el ingenuo estacional en muestra), WAPE, sesgo y RMSE, todas con IC95 por bootstrap de bloques semanales.
# MAGIC El modelo global del último origen se registra en Unity Catalog con MLflow.

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import numpy as np, pandas as pd, mlflow
from tslib import backtest as B, modelos as M, metrics as mt
from tslib.panel import construir

fh = spark.table(f"{catalog}.gold.fact_demand_daily").toPandas()
P = construir(fh, spark.table(f"{catalog}.silver.stores").toPandas(), spark.table(f"{catalog}.silver.products").toPandas(),
              spark.table(f"{catalog}.silver.holidays").toPandas().fecha, str(fh.sale_date.min())[:10], cfg["backtest"]["fin_datos"])
bk = cfg["backtest"]
ultimo = P.idx(bk["fin_datos"]) - bk["horizonte"]
origenes = [ultimo - bk["paso_dias"] * k for k in range(bk["n_origenes"] - 1, -1, -1)]
print(f"{bk['n_origenes']} orígenes cada {bk['paso_dias']} días: {P.fechas[origenes[0]].date()} → {P.fechas[origenes[-1]].date()} | horizonte {bk['horizonte']}")

# COMMAND ----------
import os
bt = B.correr(P, origenes, H=bk["horizonte"], n_jobs=os.cpu_count() or 1, con_cuantiles=True)
print(len(bt), "filas de backtest")
out = bt.assign(origen=bt.origen.astype("datetime64[ns]"))
spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.forecast_backtest")

# COMMAND ----------
# Métricas por modelo y horizonte + IC95 por bootstrap de semanas
met = B.metricas_por_horizonte(bt, horizontes=bk["horizontes_reporte"])
bajo, alto = [], []
for r in met.itertuples():
    lo, hi = B.ic_mase_por_semana(bt.dropna(subset=B.MODELOS), r.modelo, r.horizonte, bk["bootstrap_remuestreos"])
    bajo.append(lo); alto.append(hi)
met["mase_ic95_bajo"], met["mase_ic95_alto"] = bajo, alto
spark.createDataFrame(met).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_metricas")

# ¿Cada escalón justifica su complejidad? Diferencia pareada de MASE (a − b); si el IC no contiene 0, la diferencia es distinguible
pares = [("ingenuo_estacional", "ingenuo"), ("ets", "ingenuo_estacional"), ("tsb", "ets"), ("global", "ets"), ("global", "tsb")]
filas = []
for h in bk["horizontes_reporte"]:
    for a, b in pares:
        d, lo, hi = B.ic_diferencia_mase(bt, a, b, h, bk["bootstrap_remuestreos"], bk["semilla"])
        filas.append(dict(horizonte=h, a=a, b=b, dif_mase=d, ic95_bajo=lo, ic95_alto=hi, distinguible=bool(hi < 0 or lo > 0)))
dif = pd.DataFrame(filas)
spark.createDataFrame(dif).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_escalera")
display(met.round(3)); display(dif.round(3))

# COMMAND ----------
# Modelo global final (entrenado con todo lo observado hasta el último origen) → MLflow + Unity Catalog
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Shared/{catalog}_demand_forecast")
A = M.Acumulados(P)
train = M.conjunto_entrenamiento(P, A, origenes[-1])
modelo = M.entrenar_global(train)
with mlflow.start_run(run_name="global_lightgbm_rolling_origin") as run:
    mlflow.log_params({**{k: v for k, v in cfg["modelo_global"].items()}, "origenes": bk["n_origenes"], "horizonte": bk["horizonte"], "n_train": len(train)})
    g28 = met[(met.horizonte == 28) & (met.modelo == "global")].iloc[0]
    mlflow.log_metrics({"mase_h28": g28.mase, "wape_h28": g28.wape, "sesgo_h28": g28.sesgo, "rmse_h28": g28.rmse})
    info = mlflow.sklearn.log_model(modelo, "model", input_example=train[M.FEATURES].head(3), registered_model_name=f"{catalog}.ml.demand_global_h28")
print("modelo registrado:", info.model_uri)
