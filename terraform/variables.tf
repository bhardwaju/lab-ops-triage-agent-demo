variable "project_id" {
  description = "Google Cloud project ID to provision into."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{4,28}[a-z0-9]$", var.project_id))
    error_message = "project_id must be a valid Google Cloud project ID."
  }
}

variable "region" {
  description = "Region for regional resources (Artifact Registry, Cloud SQL, Agent Engine)."
  type        = string
  default     = "us-central1"
}

variable "name_prefix" {
  description = "Prefix for resource names such as the service account and repository."
  type        = string
  default     = "lab-ops"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,18}[a-z0-9]$", var.name_prefix))
    error_message = "name_prefix must be 3-20 lowercase letters, digits or hyphens."
  }
}

variable "labels" {
  description = "Labels applied to resources that support them."
  type        = map(string)
  default = {
    app        = "lab-ops-triage-agent-demo"
    managed_by = "terraform"
  }
}

variable "enable_optional_safety_apis" {
  description = "Enable the Cloud DLP and Model Armor APIs and grant the agent access to them."
  type        = bool
  default     = true
}

variable "enable_cloud_sql" {
  description = "Provision a Cloud SQL Postgres instance for persistent session state."
  type        = bool
  default     = false
}

variable "cloud_sql_tier" {
  description = "Machine tier for the optional Cloud SQL instance."
  type        = string
  default     = "db-f1-micro"
}

variable "cloud_sql_private_network" {
  description = "Self link of a VPC network for private IP. When null, the instance gets a public IP with no authorized networks, reachable only through the Cloud SQL Auth Proxy or connectors."
  type        = string
  default     = null
}

variable "cloud_sql_deletion_protection" {
  description = "Protect the optional Cloud SQL instance from accidental deletion."
  type        = bool
  default     = true
}
