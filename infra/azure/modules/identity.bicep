param prefix string
param location string
param tags object

// User-assigned (not system-assigned) so its role assignments and database admin entry exist
// BEFORE the container app starts: a system identity only exists after the app is created,
// which makes Key Vault references fail on the first revision.
resource uai 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${prefix}-api-id'
  location: location
  tags: tags
}

output id string = uai.id
output name string = uai.name
output principalId string = uai.properties.principalId
output clientId string = uai.properties.clientId
