// Infraestructura del proyecto como código. Se despliega en un grupo de recursos propio (se crea aquí).
//
//   az deployment sub what-if --location centralus --template-file infra/bicep/main.bicep --parameters infra/bicep/main.bicepparam
//   az deployment sub create  --location centralus --template-file infra/bicep/main.bicep --parameters infra/bicep/main.bicepparam
//
// Crea: grupo de recursos · cuenta ADLS Gen2 con un contenedor · Access Connector (identidad administrada que usará Unity Catalog)
//       · Azure Data Factory (identidad administrada) · y a ambas identidades el rol «Storage Blob Data Contributor» SOLO sobre el contenedor.
// NO crea: el workspace de Databricks (se reutiliza uno existente: no se añade red ni NAT gateway) ni nada dentro de Unity Catalog
// (la credencial, la ubicación externa y el catálogo se crean con infra/uc_setup.sh, porque pertenecen al plano de Databricks, no al de ARM).
targetScope = 'subscription'

@description('Región de todos los recursos')
param location string = 'centralus'

@description('Sufijo corto del proyecto; entra en los nombres de los recursos')
@minLength(3)
@maxLength(10)
param proyecto string = 'tsdemand'

@description('Etiquetas aplicadas a todos los recursos')
param tags object = {
  proyecto: 'retail-demand-forecasting-lakehouse'
  entorno: 'demo'
}

var nombreRg = 'rg-${proyecto}-cus-001'

resource rg 'Microsoft.Resources/resourceGroups@2024-03-01' = {
  name: nombreRg
  location: location
  tags: tags
}

module lago 'modules/datalake.bicep' = {
  name: 'datalake'
  scope: rg
  params: {
    location: location
    proyecto: proyecto
    tags: tags
  }
}

module adf 'modules/adf.bicep' = {
  name: 'adf'
  scope: rg
  params: {
    location: location
    proyecto: proyecto
    tags: tags
    cuentaAlmacenamiento: lago.outputs.cuentaNombre
    contenedor: lago.outputs.contenedorNombre
  }
}

output grupoDeRecursos string = rg.name
output cuentaAlmacenamiento string = lago.outputs.cuentaNombre
output contenedor string = lago.outputs.contenedorNombre
output urlLanding string = 'abfss://${lago.outputs.contenedorNombre}@${lago.outputs.cuentaNombre}.dfs.${environment().suffixes.storage}/'
output accessConnectorId string = lago.outputs.accessConnectorId
output dataFactory string = adf.outputs.nombre
