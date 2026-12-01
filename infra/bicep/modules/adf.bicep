// Azure Data Factory con identidad administrada y el rol de datos SOLO sobre el contenedor del proyecto.
// Los linked services, datasets y el pipeline se despliegan con infra/desplegar_adf.sh (por REST: el SDK de `az datafactory` descarta el tipo DatabricksJob).
param location string
param proyecto string
param tags object
param cuentaAlmacenamiento string
param contenedor string

var roleBlobDataContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'

resource st 'Microsoft.Storage/storageAccounts@2023-05-01' existing = {
  name: cuentaAlmacenamiento
}

resource blob 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' existing = {
  parent: st
  name: 'default'
}

resource cont 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' existing = {
  parent: blob
  name: contenedor
}

resource adf 'Microsoft.DataFactory/factories@2018-06-01' = {
  name: 'adf-${proyecto}-cus-001'
  location: location
  tags: tags
  identity: { type: 'SystemAssigned' }
  properties: {
    publicNetworkAccess: 'Enabled'
  }
}

resource rolAdf 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(cont.id, adf.id, roleBlobDataContributor)
  scope: cont
  properties: {
    principalId: adf.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleBlobDataContributor)
  }
}

output nombre string = adf.name
output principalId string = adf.identity.principalId
