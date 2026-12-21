output "agent_service_account_email" {
  description = "Runtime service account. Pass it to `adk deploy agent_engine --service_account`."
  value       = google_service_account.agent.email
}

output "artifact_registry_repository" {
  description = "Docker repository path for agent images."
  value       = "${google_artifact_registry_repository.images.location}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "secret_ids" {
  description = "Secret Manager secret IDs the agent reads at runtime."
  value       = { for key, secret in google_secret_manager_secret.agent : key => secret.secret_id }
}

output "enabled_services" {
  description = "APIs enabled by this configuration."
  value       = sort([for service in google_project_service.enabled : service.service])
}

output "cloud_sql_connection_name" {
  description = "Connection name for the Cloud SQL Auth Proxy, or null when Cloud SQL is disabled."
  value       = var.enable_cloud_sql ? google_sql_database_instance.sessions[0].connection_name : null
}

output "cloud_sql_private_ip" {
  description = "Private IP of the Cloud SQL instance, or null when not applicable."
  value       = var.enable_cloud_sql ? google_sql_database_instance.sessions[0].private_ip_address : null
}

output "deploy_command" {
  description = "Agent CLI command that deploys the agent to Vertex AI Agent Engine with this identity."
  value       = "adk deploy agent_engine --project=${var.project_id} --region=${var.region} --display_name=lab-ops-triage-agent-demo --service_account=${google_service_account.agent.email} --otel_to_cloud lab_ops_triage_agent"
}
