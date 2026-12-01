# Databricks notebook source
# MAGIC %md
# MAGIC ## _cfg — configuración compartida
# MAGIC Lee `config/parametros.yaml` (única fuente de parámetros) y aplica las sobrescrituras del widget `params` (`seccion.clave=valor;seccion.clave=valor`).
# MAGIC Así un job puede cambiar, por ejemplo, `backtest.n_origenes=8` sin tocar código.

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
dbutils.widgets.text("params", "", "Sobrescrituras: seccion.clave=valor;...")
from tslib import config as _config
cfg = _config.aplicar(_config.cargar(RAIZ, dbutils.widgets.get("params")))
print("config:", {k: v for k, v in cfg.items() if k in ("backtest", "regimen")})
