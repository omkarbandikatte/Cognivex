// Cognivex on Azure: one resource group per ephemeral environment.
// NOT DEPLOYED. Deploying creates billable resources; see docs/AZURE_DEPLOYMENT.md for the
// approval checklist, cost estimate and teardown. Compile and lint locally with:
//   az bicep build --file infra/azure/main.bicep --stdout > /dev/null
targetScope = 'resourceGroup'

@description('Short environment name, used in resource names (e.g. dev).')
@maxLength(8)
param env string = 'dev'

param location string = resourceGroup().location

@description('Container image, e.g. ghcr.io/<owner>/cognivex-api:<git-sha>. Pin a digest or SHA, never :latest.')
param image string

@description('Email for budget alerts.')
param alertEmail string

@description('Monthly budget for the whole resource group, in the billing currency.')
@minValue(1)
param monthlyBudget int = 30

@description('Delete-by date (YYYY-MM-DD) recorded as a tag; teardown is manual or scheduled.')
param ttl string

@description('HMAC key for audit chaining and model signing (>= 32 chars). Stored only in Key Vault.')
@secure()
@minLength(32)
param secretKey string

param budgetStartDate string = utcNow('yyyy-MM-01')

var prefix = 'cvx${env}'
var suffix = uniqueString(resourceGroup().id)
var tags = {
  project: 'cognivex'
  env: env
  ttl: ttl
  'managed-by': 'bicep'
}

module monitoring 'modules/monitoring.bicep' = {
  name: 'monitoring'
  params: { prefix: prefix, location: location, tags: tags }
}

module identity 'modules/identity.bicep' = {
  name: 'identity'
  params: { prefix: prefix, location: location, tags: tags }
}

module vault 'modules/keyvault.bicep' = {
  name: 'keyvault'
  params: {
    name: '${prefix}kv${take(suffix, 8)}'
    location: location
    tags: tags
    readerPrincipalId: identity.outputs.principalId
    secretKey: secretKey
  }
}

module storage 'modules/storage.bicep' = {
  name: 'storage'
  params: { name: '${prefix}st${take(suffix, 10)}', location: location, tags: tags }
}

module database 'modules/postgres.bicep' = {
  name: 'postgres'
  params: {
    name: '${prefix}-pg-${take(suffix, 6)}'
    location: location
    tags: tags
    adminPrincipalId: identity.outputs.principalId
    adminPrincipalName: identity.outputs.name
  }
}

module app 'modules/containerapp.bicep' = {
  name: 'containerapp'
  params: {
    prefix: prefix
    location: location
    tags: tags
    image: image
    identityId: identity.outputs.id
    identityClientId: identity.outputs.clientId
    logAnalyticsName: monitoring.outputs.workspaceName
    appInsightsConnectionString: monitoring.outputs.appInsightsConnectionString
    storageAccountName: storage.outputs.name
    shareName: storage.outputs.shareName
    secretKeyUri: vault.outputs.secretKeyUri
    databaseUrl: 'postgresql+psycopg://${identity.outputs.name}@${database.outputs.fqdn}:5432/${database.outputs.databaseName}?sslmode=require'
  }
}

module budget 'modules/budget.bicep' = {
  name: 'budget'
  params: { amount: monthlyBudget, email: alertEmail, startDate: budgetStartDate }
}

output apiUrl string = app.outputs.url
output resourceGroupName string = resourceGroup().name
