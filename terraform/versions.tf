terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0, < 8.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # State contains resource metadata and, when Cloud SQL is enabled, the
  # generated database password. Use a remote backend with encryption and
  # restricted access for anything beyond a throwaway demo, for example:
  #
  # backend "gcs" {
  #   bucket = "your-terraform-state-bucket"
  #   prefix = "lab-ops-triage-agent-demo"
  # }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
