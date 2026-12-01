# Databricks notebook source
# MAGIC %md
# MAGIC ## 02 · Silver — maestros (tiendas, productos) y calendario de feriados
# MAGIC Tipa los maestros y los guarda con `MERGE` por llave. Los maestros no tienen suciedad: lo importante es que sus llaves existen antes de validar las ventas (integridad referencial).

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.silver.stores (store_id STRING NOT NULL, region STRING NOT NULL, escala DOUBLE NOT NULL)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.silver.products (sku_id STRING NOT NULL, categoria STRING NOT NULL, lanzamiento DATE NOT NULL)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.silver.holidays (fecha DATE NOT NULL, nombre STRING)""")
spark.sql(f"""MERGE INTO {catalog}.silver.stores t USING (SELECT trim(store_id) store_id, trim(region) region, CAST(escala AS DOUBLE) escala FROM {catalog}.bronze.staging_stores) s
              ON t.store_id = s.store_id WHEN MATCHED AND (t.region <> s.region OR t.escala <> s.escala) THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")
spark.sql(f"""MERGE INTO {catalog}.silver.products t USING (SELECT trim(sku_id) sku_id, trim(categoria) categoria, CAST(lanzamiento AS DATE) lanzamiento FROM {catalog}.bronze.staging_products) s
              ON t.sku_id = s.sku_id WHEN MATCHED AND (t.categoria <> s.categoria OR t.lanzamiento <> s.lanzamiento) THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")
spark.sql(f"""MERGE INTO {catalog}.silver.holidays t USING (SELECT DISTINCT CAST(fecha AS DATE) fecha, nombre FROM {catalog}.bronze.staging_holidays) s
              ON t.fecha = s.fecha WHEN NOT MATCHED THEN INSERT *""")
for t in ("stores", "products", "holidays"):
    print(t, spark.table(f"{catalog}.silver.{t}").count())
