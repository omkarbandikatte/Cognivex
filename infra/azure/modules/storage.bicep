param name string
param location string
param tags object

// Model artefacts live on an Azure Files share mounted at /app/models, because the model store
// is file-based. SMB mounts in Container Apps authenticate with the account key, so shared-key
// access must stay on (documented trade-off; a Blob-backed store with managed identity avoids it).
resource account 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: name
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
    allowSharedKeyAccess: true
  }
}

resource files 'Microsoft.Storage/storageAccounts/fileServices@2023-05-01' = {
  parent: account
  name: 'default'
}

resource share 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  parent: files
  name: 'models'
  properties: { shareQuota: 5 } // GiB
}

output name string = account.name
output shareName string = share.name
