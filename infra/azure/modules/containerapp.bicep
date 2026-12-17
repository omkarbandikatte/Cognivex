param prefix string
param location string
param tags object
param image string
param identityId string
param identityClientId string
param logAnalyticsName string
@secure()
param appInsightsConnectionString string
param storageAccountName string
param shareName string
#disable-next-line secure-secrets-in-params // a Key Vault reference URI, not the secret itself
param secretKeyUri string
param databaseUrl string

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' existing = {
  name: logAnalyticsName
}

resource storageAccount 'Microsoft.Storage/storageAccounts@2023-05-01' existing = {
  name: storageAccountName
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-env'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
    workloadProfiles: [{ name: 'Consumption', workloadProfileType: 'Consumption' }]
  }
}

resource modelShare 'Microsoft.App/managedEnvironments/storages@2024-03-01' = {
  parent: environment
  name: 'models'
  properties: {
    azureFile: {
      accountName: storageAccountName
      accountKey: storageAccount.listKeys().keys[0].value
      shareName: shareName
      accessMode: 'ReadWrite'
    }
  }
}

resource api 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-api'
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identityId}': {} }
  }
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false // HTTP is redirected to HTTPS
      }
      secrets: [
        // resolved from Key Vault by the managed identity; the value never appears in the template
        { name: 'secret-key', keyVaultUrl: secretKeyUri, identity: identityId }
        { name: 'appinsights', value: appInsightsConnectionString }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: image
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: [
            { name: 'COGNIVEX_ENV', value: 'prod' }
            { name: 'COGNIVEX_DATABASE_URL', value: databaseUrl }
            { name: 'COGNIVEX_DB_ENTRA_AUTH', value: 'true' }
            { name: 'AZURE_CLIENT_ID', value: identityClientId } // which identity DefaultAzureCredential uses
            { name: 'COGNIVEX_SECRET_KEY', secretRef: 'secret-key' }
            { name: 'COGNIVEX_MODEL_DIR', value: '/app/models' }
            { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', secretRef: 'appinsights' }
          ]
          volumeMounts: [{ volumeName: 'models', mountPath: '/app/models' }]
          probes: [
            { type: 'Liveness', httpGet: { path: '/health', port: 8000 }, periodSeconds: 30 }
            { type: 'Readiness', httpGet: { path: '/ready', port: 8000 }, periodSeconds: 10 }
            { type: 'Startup', httpGet: { path: '/health', port: 8000 }, failureThreshold: 30, periodSeconds: 5 }
          ]
        }
      ]
      volumes: [{ name: 'models', storageType: 'AzureFile', storageName: modelShare.name }]
      scale: {
        minReplicas: 0 // scale to zero when idle: no compute cost; first request pays a cold start
        maxReplicas: 3
        rules: [{ name: 'http', http: { metadata: { concurrentRequests: '30' } } }]
      }
    }
  }
}

output url string = 'https://${api.properties.configuration.ingress.fqdn}'
