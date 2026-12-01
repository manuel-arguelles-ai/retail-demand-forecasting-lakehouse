# Databricks notebook source
# MAGIC %md
# MAGIC ## 99 · Reset del demo
# MAGIC Borra las tablas del catálogo y los *checkpoints* de Auto Loader para repetir la corrida desde cero (la validación inicial espera el estado previo al lote incremental).
# MAGIC El modelo registrado y el catálogo no se borran. **Solo toca este catálogo.**

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
for esquema in ["bronze", "silver", "gold"]:
    for t in spark.sql(f"SHOW TABLES IN {catalog}.{esquema}").collect():
        spark.sql(f"DROP TABLE IF EXISTS {catalog}.{esquema}.{t.tableName}")
dbutils.fs.rm(f"{landing_root}/_checkpoints", True)
print("reset completo en", catalog)
