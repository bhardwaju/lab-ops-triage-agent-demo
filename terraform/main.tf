locals {
  # Secret IDs must match lab_ops_triage_agent/secrets.py (secret_id_for) and
  # lab_ops_triage_agent/context/sessions.py (DB_PASSWORD_SECRET_ID).
  secret_ids = {
    google_api_key = "lab-ops-google-api-key"
    db_password    = "lab-ops-db-password"
  }

  core_services = [
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "iam.googleapis.com",
    "logging.googleapis.com",
    "secretmanager.googleapis.com",
  ]
  safety_services = var.enable_optional_safety_apis ? [
    "dlp.googleapis.com",
    "modelarmor.googleapis.com",
  ] : []
  sql_services = var.enable_cloud_sql ? ["sqladmin.googleapis.com"] : []
  services     = toset(concat(local.core_services, local.safety_services, local.sql_services))

  # Least privilege: only what the running agent calls. Secret access is
  # granted per secret below, not project-wide.
  core_roles = [
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
  ]
  safety_roles = var.enable_optional_safety_apis ? [
    "roles/dlp.user",
    "roles/modelarmor.user",
  ] : []
  sql_roles   = var.enable_cloud_sql ? ["roles/cloudsql.client"] : []
  agent_roles = toset(concat(local.core_roles, local.safety_roles, local.sql_roles))
}

# ---------------------------------------------------------------------------
# APIs
# ---------------------------------------------------------------------------

resource "google_project_service" "enabled" {
  for_each = local.services

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# ---------------------------------------------------------------------------
# Runtime identity (least privilege)
# ---------------------------------------------------------------------------

resource "google_service_account" "agent" {
  project      = var.project_id
  account_id   = "${var.name_prefix}-triage-agent"
  display_name = "Lab Ops Triage Agent runtime"
  description  = "Runtime identity for the lab-ops-triage-agent-demo ADK agent."

  depends_on = [google_project_service.enabled]
}

resource "google_project_iam_member" "agent" {
  for_each = local.agent_roles

  project = var.project_id
  role    = each.value
  member  = google_service_account.agent.member
}

# ---------------------------------------------------------------------------
# Artifact Registry (container images)
# ---------------------------------------------------------------------------

resource "google_artifact_registry_repository" "images" {
  project       = var.project_id
  location      = var.region
  repository_id = "${var.name_prefix}-triage-agent"
  description   = "Container images for the lab-ops-triage-agent-demo ADK agent."
  format        = "DOCKER"
  labels        = var.labels

  depends_on = [google_project_service.enabled]
}

resource "google_artifact_registry_repository_iam_member" "agent_reader" {
  project    = var.project_id
  location   = google_artifact_registry_repository.images.location
  repository = google_artifact_registry_repository.images.name
  role       = "roles/artifactregistry.reader"
  member     = google_service_account.agent.member
}

# ---------------------------------------------------------------------------
# Secret Manager
#
# Terraform creates the secret containers and grants the agent read access to
# exactly these secrets. The Gemini API key value is never handled by
# Terraform, so it never enters state. Add it out of band:
#
#   printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add \
#     lab-ops-google-api-key --data-file=- --project "$PROJECT_ID"
# ---------------------------------------------------------------------------

resource "google_secret_manager_secret" "agent" {
  for_each = local.secret_ids

  project   = var.project_id
  secret_id = each.value
  labels    = var.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled]
}

resource "google_secret_manager_secret_iam_member" "agent_accessor" {
  for_each = google_secret_manager_secret.agent

  project   = var.project_id
  secret_id = each.value.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.agent.member
}

# ---------------------------------------------------------------------------
# Optional: Cloud SQL Postgres for persistent session state
# ---------------------------------------------------------------------------

resource "random_password" "db" {
  count = var.enable_cloud_sql ? 1 : 0

  length  = 32
  special = false
}

resource "google_sql_database_instance" "sessions" {
  count = var.enable_cloud_sql ? 1 : 0

  project             = var.project_id
  name                = "${var.name_prefix}-sessions"
  region              = var.region
  database_version    = "POSTGRES_16"
  deletion_protection = var.cloud_sql_deletion_protection

  settings {
    tier              = var.cloud_sql_tier
    availability_type = "ZONAL"
    user_labels       = var.labels

    ip_configuration {
      ipv4_enabled    = var.cloud_sql_private_network == null
      private_network = var.cloud_sql_private_network
      ssl_mode        = "ENCRYPTED_ONLY"
    }

    backup_configuration {
      enabled = true
    }
  }

  depends_on = [google_project_service.enabled]
}

resource "google_sql_database" "sessions" {
  count = var.enable_cloud_sql ? 1 : 0

  project  = var.project_id
  instance = google_sql_database_instance.sessions[0].name
  name     = "lab_ops_sessions"
}

resource "google_sql_user" "agent" {
  count = var.enable_cloud_sql ? 1 : 0

  project  = var.project_id
  instance = google_sql_database_instance.sessions[0].name
  name     = "lab_ops_agent"
  password = random_password.db[0].result
}

# The generated database password is stored in Secret Manager so the agent
# can read it at runtime. Note that it is also present in Terraform state.
resource "google_secret_manager_secret_version" "db_password" {
  count = var.enable_cloud_sql ? 1 : 0

  secret      = google_secret_manager_secret.agent["db_password"].id
  secret_data = random_password.db[0].result
}
