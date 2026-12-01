# Cómo ejecutarlo

Todo valor configurable es un parámetro: nada de lo siguiente exige editar archivos. Los nombres usados son los del despliegue de referencia; cada uno se puede cambiar con la variable indicada.

## 1. Solo local (sin Azure, sin Spark)

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas pytest pyyaml scipy statsmodels pyarrow     # pruebas offline
pytest -q                                                            # generador, oráculo, contratos, métricas, jerarquía, anomalías, monitoreo, bundle, config

pip install lightgbm statsforecast prophet scikit-learn matplotlib   # para reproducir los experimentos
python data/generar.py                                               # regenera los CSV y qa/verdad.json (semilla fija)
python qa/oraculo.py > qa/esperado.json                              # cifras de control (solo pandas)
python tools/backtest_local.py 26                                    # backtest completo, ~20 min en 10 núcleos
```

## 2. Infraestructura (Bicep)

El proyecto se despliega en su propio grupo de recursos. `proyecto` es el sufijo de todos los nombres.

```bash
az deployment sub what-if --location centralus --template-file infra/bicep/main.bicep --parameters infra/bicep/main.bicepparam
az deployment sub create  --location centralus --template-file infra/bicep/main.bicep --parameters infra/bicep/main.bicepparam --name tsdemand-infra
```

Crea: grupo de recursos, cuenta ADLS Gen2 con un contenedor, Access Connector, Azure Data Factory y los roles. **No** crea el workspace (se reutiliza uno existente, sin red nueva ni NAT gateway) ni nada dentro de Unity Catalog.

Unity Catalog (una vez, con un perfil del workspace; `<ID>` es el que devuelve `accessConnectorId` en las salidas del despliegue):

```bash
databricks --profile <perfil> storage-credentials create --json '{"name":"cred-tsdemand","azure_managed_identity":{"access_connector_id":"<ID>"}}'
databricks --profile <perfil> external-locations create ext_tsdemand abfss://<contenedor>@<cuenta>.dfs.core.windows.net/ cred-tsdemand
```

## 3. Bundle

```bash
export DATABRICKS_BUNDLE_ENGINE=direct          # evita descargar Terraform
databricks bundle validate -t prod --profile <perfil> \
  --var managed_location=abfss://<contenedor>@<cuenta>.dfs.core.windows.net/catalog \
  --var landing_url=abfss://<contenedor>@<cuenta>.dfs.core.windows.net/landing \
  --var alert_email=<correo>
databricks bundle deploy   -t prod --profile <perfil> <mismas --var>
databricks bundle run      -t prod --profile <perfil> ts_orchestrator <mismas --var>   # o una sola etapa: ts_modelado, ts_jerarquia…
```

Variables: `catalog`, `managed_location`, `landing_url`, `alert_email` y `params`. `params` sobrescribe claves de `config/parametros.yaml`:

```bash
--var params="backtest.n_origenes=8;probabilistico.nivel_nominal=0.9"
```

## 4. Azure Data Factory

ADF copia los CSV desde la URL raw del repositorio al landing y dispara el orquestador. La identidad administrada de ADF recibe el rol de datos solo sobre el contenedor (Bicep); además debe registrarse en el workspace con el entitlement `workspace-access` y `CAN_MANAGE_RUN` **solo** sobre el orquestador.

```bash
APP=$(az ad sp show --id "$(az datafactory show -g <rg> -n <factory> --query identity.principalId -o tsv)" --query appId -o tsv)
databricks --profile <perfil> service-principals create --json "{\"applicationId\":\"$APP\",\"displayName\":\"<factory>\",\"entitlements\":[{\"value\":\"workspace-access\"}]}"
databricks --profile <perfil> permissions update jobs <job_id_orquestador> --json "{\"access_control_list\":[{\"service_principal_name\":\"$APP\",\"permission_level\":\"CAN_MANAGE_RUN\"}]}"

RG=<rg> FACTORY=<factory> SUB=<suscripción> DATABRICKS_JOB_ID=<job_id_orquestador> WORKSPACE=<workspace> WS_RG=<rg del workspace> \
STORAGE_ACCOUNT=<cuenta> DATABRICKS_HOST=https://<host>.azuredatabricks.net bash infra/desplegar_adf.sh
az datafactory pipeline create-run -g <rg> --factory-name <factory> --name pl_tsdemand_ingest
```

El pipeline se despliega por REST: el SDK antiguo de `az datafactory` descarta el tipo de la actividad `DatabricksJob`.

## 5. Repetir la corrida desde cero

La validación inicial espera el estado previo al lote incremental, así que repetir exige borrar las tablas y los *checkpoints*: ejecutar `notebooks/99_reset_demo.py` (solo toca el catálogo indicado) y volver a disparar el orquestador.

## 6. Diagnóstico

`python tools/errores_run.py <run_id_del_orquestador> [perfil]` recorre el árbol Run Job → job hijo → notebook y muestra el error de cada tarea hoja que falló.
