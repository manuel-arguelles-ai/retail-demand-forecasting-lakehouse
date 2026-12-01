# Databricks notebook source
# MAGIC %md
# MAGIC ## 10 · MLOps de series de tiempo — monitoreo de deriva, degradación del error y regla de reentrenamiento
# MAGIC Se simula un modelo **en servicio y sin reentrenar** (congelado un día antes del quiebre inyectado) y se mide, por región y semana, tres señales:
# MAGIC 1. **Error vs validación**: MASE del modelo en servicio frente al error de validación previo al despliegue.
# MAGIC 2. **Deriva de entradas (PSI)** del nivel de venta reciente de cada serie frente al de entrenamiento.
# MAGIC 3. **Challenger**: el modelo en servicio frente a uno reentrenado en sombra con los mismos datos.
# MAGIC La regla (`monitoreo.regla_reentrenamiento`) reentrena si una señal se mantiene `monitoreo.consecutivos` orígenes seguidos. Se registra el modelo en Unity Catalog con el alias `champion`.

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import json, numpy as np, pandas as pd, mlflow
from mlflow import MlflowClient
from tslib import mlops, monitoreo as Mo
from tslib.panel import construir

fh = spark.table(f"{catalog}.gold.fact_demand_daily").toPandas()
P = construir(fh, spark.table(f"{catalog}.silver.stores").toPandas(), spark.table(f"{catalog}.silver.products").toPandas(),
              spark.table(f"{catalog}.silver.holidays").toPandas().fecha, str(fh.sale_date.min())[:10], cfg["backtest"]["fin_datos"])
bt = spark.table(f"{catalog}.gold.forecast_backtest").toPandas()
V = json.loads((RAIZ / "qa" / "verdad.json").read_text())
tau0 = P.idx(V["quiebre_estructural"]["fecha"]) - 5          # el modelo «sale a producción» 5 días antes del quiebre
t = mlops.congelado_vs_reentrenado(P, bt, tau0, cfg["backtest"]["horizonte"])
mo = cfg["monitoreo"]
res = []
for reg, s in t.groupby("region"):
    s = s.reset_index(drop=True)
    r = Mo.regla_reentrenamiento(s.rename(columns={"mase_congelado": "mase"}), mase_col="mase", psi_col="psi_m28", referencia=float(s.mase_referencia_validacion.iloc[0]),
                                 challenger_col="mase_reentrenado", factor=mo["factor_error"], psi_umbral=mo["psi_umbral"], consecutivos=mo["consecutivos"],
                                 ventana=mo["ventana_origenes"], factor_challenger=mo["factor_error"])
    r["region"] = reg
    res.append(r)
mon = pd.concat(res)
mon["dias_desde_quiebre"] = (mon.origen - pd.Timestamp(V["quiebre_estructural"]["fecha"])).dt.days
spark.createDataFrame(mon.assign(origen=mon.origen.astype("datetime64[ns]"))).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_monitoreo")
primera = mon[mon.reentrenar].groupby("region").dias_desde_quiebre.min()
print("primer origen con reentrenar=True, en días desde el quiebre:", primera.to_dict())
display(mon[["region", "origen", "mase", "mase_reentrenado", "psi_m28", "sen_error_consec", "sen_psi_consec", "sen_challenger_consec", "reentrenar"]].round(3))

# COMMAND ----------
# Registro: el modelo reentrenado más reciente (06) recibe el alias `champion`; el congelado queda como referencia de la comparación
mlflow.set_registry_uri("databricks-uc")
cli = MlflowClient()
nombre = f"{catalog}.ml.demand_global_h28"
ultima = max(int(v.version) for v in cli.search_model_versions(f"name = '{nombre}'"))
cli.set_registered_model_alias(nombre, "champion", ultima)
print(f"{nombre}: alias champion → versión {ultima}")
