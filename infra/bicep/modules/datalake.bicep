// Cuenta ADLS Gen2 + contenedor + Access Connector, con el rol de datos SOLO sobre el contenedor.
param location string
param proyecto string
param tags object

var cuenta = 'st${proyecto}cus001'                     // 3-24 caracteres, minúsculas y dígitos
var contenedor = proyecto
var roleBlobDataContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'   // Storage Blob Data Contributor (rol integrado de Azure)
var roleBlobDelegator = 'db58b8e5-c6ad-4a2a-8342-4190687cbf4a'          // Storage Blob Delegator: solo permite generar la user delegation key

resource st 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: cuenta
  location: location
  tags: tags
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    isHnsEnabled: true                                  // jerarquía de espacios de nombres = ADLS Gen2
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
    allowSharedKeyAccess: false                         // sin claves de cuenta: solo identidades (Entra ID)
    accessTier: 'Hot'
  }
}

resource blob 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: st
  name: 'default'
}

resource cont 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blob
  name: contenedor
  properties: { publicAccess: 'None' }
}

resource ac 'Microsoft.Databricks/accessConnectors@2024-05-01' = {
  name: 'ac-${proyecto}-cus-001'
  location: location
  tags: tags
  identity: { type: 'SystemAssigned' }
}

// El alcance del rol es el contenedor, no la cuenta: mínimo privilegio.
resource rolUc 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(cont.id, ac.id, roleBlobDataContributor)
  scope: cont
  properties: {
    principalId: ac.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleBlobDataContributor)
  }
}

// Con las claves de cuenta deshabilitadas, Unity Catalog accede por SAS de delegación de usuario. Generar esa clave es una acción de la CUENTA (no del contenedor),
// por eso este rol, que no da lectura ni escritura de datos, se asigna a nivel de cuenta.
resource rolDelegador 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(st.id, ac.id, roleBlobDelegator)
  scope: st
  properties: {
    principalId: ac.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleBlobDelegator)
  }
}

output cuentaNombre string = st.name
output contenedorNombre string = cont.name
output accessConnectorId string = ac.id
