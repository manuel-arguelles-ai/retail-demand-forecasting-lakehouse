# Databricks notebook source
# MAGIC %md
# MAGIC ## utilities — variables y funciones compartidas
# MAGIC Todos los notebooks hacen `%run ./utilities`. El catálogo llega como parámetro: cada entorno del bundle (`dev`, `prod`) envía el suyo.

# COMMAND ----------
dbutils.widgets.text("catalog", "tsdemand", "Catálogo")
catalog = dbutils.widgets.get("catalog")
landing_root = f"/Volumes/{catalog}/landing/raw"      # Volume donde llegan los CSV
try:
    spark.sql(f"USE CATALOG {catalog}")
except Exception as e:      # desde un catálogo vacío, 00_setup_catalog lo crea después; cualquier otro error sí se propaga
    if "NO_SUCH_CATALOG" not in str(e):
        raise
    print(f"el catálogo {catalog} aún no existe: lo crea 00_setup_catalog")
print("catalog:", catalog, "| landing:", landing_root)

# COMMAND ----------
import sys
from pathlib import Path

def raiz_bundle() -> Path:
    """La carpeta del bundle (la que contiene `notebooks/`, `src/` y `contracts/`), resuelta desde la ruta real del notebook."""
    try:
        nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
        p = Path(nb if nb.startswith("/Workspace") else "/Workspace" + nb).parent.parent
        if (p / "src").is_dir():
            return p
    except Exception:
        pass
    return Path("..").resolve()

RAIZ = raiz_bundle()
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))      # `import tslib` funciona igual aquí que en las pruebas locales

# COMMAND ----------
# MAGIC %md
# MAGIC ### Registro de cargas
# MAGIC Cada `MERGE` anota cuántas filas insertó y actualizó en `gold.load_log`. El historial de Delta se recorta con el tiempo; este registro no. La validación lo lee para demostrar que una segunda pasada del mismo lote inserta 0 y actualiza 0.

# COMMAND ----------
def anotar_merge(tabla: str, modo: str):
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.gold.load_log
                  (tabla STRING, modo STRING, momento TIMESTAMP, insertadas BIGINT, actualizadas BIGINT, filas_tabla BIGINT)""")
    h = spark.sql(f"DESCRIBE HISTORY {catalog}.{tabla}").filter("operation = 'MERGE'").orderBy("version", ascending=False).first()
    m = h["operationMetrics"]
    ins, upd = int(m.get("numTargetRowsInserted") or 0), int(m.get("numTargetRowsUpdated") or 0)
    filas = spark.table(f"{catalog}.{tabla}").count()
    spark.sql(f"INSERT INTO {catalog}.gold.load_log VALUES ('{tabla}', '{modo}', current_timestamp(), {ins}, {upd}, {filas})")
    print(f"MERGE {tabla} [{modo}]: insertadas={ins} actualizadas={upd} filas={filas}")
    return ins, upd
