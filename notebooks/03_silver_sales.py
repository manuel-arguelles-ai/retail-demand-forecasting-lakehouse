# Databricks notebook source
# MAGIC %md
# MAGIC ## 03 · Silver — ventas diarias limpias, cuarentena y `MERGE` idempotente
# MAGIC Reglas (las mismas que recalcula `qa/oraculo.py`, que no comparte código con este notebook):
# MAGIC 1. Duplicado exacto de la fila cruda → se elimina (se cuenta).
# MAGIC 2. `store_id` fuera del maestro → cuarentena `tienda_desconocida`.
# MAGIC 3. Fecha ilegible (`yyyy-MM-dd` o `dd/MM/yyyy`) → cuarentena `fecha_invalida`.
# MAGIC 4. Unidades nulas → cuarentena `unidades_nulas`. 5. Unidades negativas → cuarentena `unidades_negativas`.
# MAGIC 6. `MERGE` por `(sale_date, store_id, sku_id)`: **solo actualiza si algo cambió**. Así los datos tardíos entran como inserciones, las correcciones como actualizaciones, y repetir el mismo lote da 0 insertadas y 0 actualizadas.
# MAGIC
# MAGIC **Un día sin fila NO es un cero**: significa tienda cerrada o producto aún no lanzado. Silver no inventa ceros.

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
dbutils.widgets.dropdown("load_mode", "initial", ["initial", "incremental"], "Modo de carga")
load_mode = dbutils.widgets.get("load_mode")
from pyspark.sql import functions as F

spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.silver.sales (sale_date DATE, store_id STRING, sku_id STRING, units INT, price DOUBLE, promo_flag INT)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.silver.sales_quarantine (load_mode STRING, motivo STRING, sale_date STRING, store_id STRING, sku_id STRING, units STRING, price STRING, promo_flag STRING)""")
raw = spark.table(f"{catalog}.bronze.staging_sales").select("sale_date", "store_id", "sku_id", "units", "price", "promo_flag")
n_crudas = raw.count()
dedup = raw.dropDuplicates()
n_dup = n_crudas - dedup.count()

# COMMAND ----------
t = (dedup.withColumn("fecha", F.coalesce(F.expr("try_to_date(sale_date, 'yyyy-MM-dd')"), F.expr("try_to_date(sale_date, 'dd/MM/yyyy')")))
          .withColumn("u", F.col("units").try_cast("int")).withColumn("conocida", F.col("store_id").isin([r[0] for r in spark.table(f"{catalog}.silver.stores").select("store_id").collect()])))
motivo = (F.when(~F.col("conocida"), "tienda_desconocida").when(F.col("fecha").isNull(), "fecha_invalida")
           .when(F.col("u").isNull(), "unidades_nulas").when(F.col("u") < 0, "unidades_negativas"))
t = t.withColumn("motivo", motivo)

# cuarentena: la fase se reemplaza, no se acumula (repetir el lote no duplica)
spark.sql(f"DELETE FROM {catalog}.silver.sales_quarantine WHERE load_mode = '{load_mode}'")
(t.filter("motivo IS NOT NULL").select(F.lit(load_mode).alias("load_mode"), "motivo", "sale_date", "store_id", "sku_id", "units", "price", "promo_flag")
  .write.mode("append").saveAsTable(f"{catalog}.silver.sales_quarantine"))
validas = (t.filter("motivo IS NULL").select(F.col("fecha").alias("sale_date"), "store_id", "sku_id", F.col("u").alias("units"),
                                             F.col("price").try_cast("double").alias("price"), F.col("promo_flag").try_cast("int").alias("promo_flag"))
             .dropDuplicates(["sale_date", "store_id", "sku_id"]))
validas.createOrReplaceTempView("lote_valido")

# COMMAND ----------
spark.sql(f"""MERGE INTO {catalog}.silver.sales t USING lote_valido s
              ON t.sale_date = s.sale_date AND t.store_id = s.store_id AND t.sku_id = s.sku_id
              WHEN MATCHED AND (t.units <> s.units OR t.price <> s.price OR t.promo_flag <> s.promo_flag) THEN UPDATE SET *
              WHEN NOT MATCHED THEN INSERT *""")
ins, upd = anotar_merge("silver.sales", load_mode)
q = {r["motivo"]: r["n"] for r in spark.table(f"{catalog}.silver.sales_quarantine").filter(f"load_mode = '{load_mode}'").groupBy("motivo").count().withColumnRenamed("count", "n").collect()}
print(f"[{load_mode}] crudas={n_crudas} duplicados_exactos={n_dup} cuarentena={q} | silver={spark.table(f'{catalog}.silver.sales').count()}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Constraints de Delta
# MAGIC Se aplican en `10_calidad` a partir de `contracts/silver_sales.yaml`: el motor rechaza una escritura inválida aunque la limpieza falle.
