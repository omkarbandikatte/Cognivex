param name string
param location string
param tags object
param readerPrincipalId string
@secure()
param secretKey string

var keyVaultSecretsUser = '4633458b-17de-408a-b874-0445c86b69e6' // built-in role definition id

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: name
  location: location
  tags: tags
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true // Azure RBAC, not legacy access policies
    enableSoftDelete: true
    softDeleteRetentionInDays: 7 // ephemeral env: short, but deletes are still recoverable
    publicNetworkAccess: 'Enabled' // private endpoints cost extra; see the trade-offs doc
  }
}

resource signingKey 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: kv
  name: 'cognivex-secret-key'
  properties: { value: secretKey, contentType: 'HMAC key' }
}

// Least privilege: the API identity can READ secrets in this vault only.
resource reader 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: kv
  name: guid(kv.id, readerPrincipalId, keyVaultSecretsUser)
  properties: {
    principalId: readerPrincipalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', keyVaultSecretsUser)
  }
}

output secretKeyUri string = signingKey.properties.secretUri
