"""Secure secret management, configuration and repository hygiene."""

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from lab_ops_triage_agent import secrets as secrets_module
from lab_ops_triage_agent.config import Settings, get_settings
from lab_ops_triage_agent.secrets import (
    fetch_from_secret_manager,
    get_secret,
    hydrate_environment,
    secret_id_for,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SM_ENABLED = Settings(use_secret_manager=True, google_cloud_project="demo-project")


def load_ci_checks():
    spec = importlib.util.spec_from_file_location(
        "ci_checks", REPO_ROOT / "scripts" / "ci_checks.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci_checks = load_ci_checks()


# ------------------------------------------------------------ configuration


def test_defaults_are_safe_and_local():
    settings = Settings()
    assert settings.fast_model == "gemini-2.5-flash"
    assert settings.reasoning_model == "gemini-2.5-pro"
    assert settings.refund_confirmation_threshold_usd == 250.0
    assert settings.session_backend == "sqlite"
    assert settings.session_db_url.startswith("sqlite+aiosqlite:///")
    assert settings.use_secret_manager is False
    assert settings.dlp_enabled is False and settings.model_armor_template is None
    assert settings.trace_exporter == "none"
    assert settings.log_json is True


def test_settings_are_read_from_the_environment():
    settings = Settings.from_env(
        {
            "LAB_OPS_FAST_MODEL": "fast-x",
            "LAB_OPS_REASONING_MODEL": "deep-y",
            "LAB_OPS_REFUND_CONFIRMATION_THRESHOLD_USD": "100",
            "LAB_OPS_SESSION_BACKEND": "postgres",
            "LAB_OPS_DB_PORT": "6543",
            "LAB_OPS_USE_SECRET_MANAGER": "true",
            "LAB_OPS_LOG_JSON": "false",
            "LAB_OPS_TRACE_EXPORTER": "otlp",
            "GOOGLE_CLOUD_PROJECT": "demo-project",
            "LAB_OPS_ENVIRONMENT": "  ",
        }
    )
    assert (settings.fast_model, settings.reasoning_model) == ("fast-x", "deep-y")
    assert settings.refund_confirmation_threshold_usd == 100.0
    assert settings.session_backend == "postgres" and settings.db_port == 6543
    assert settings.use_secret_manager is True and settings.log_json is False
    assert settings.trace_exporter == "otlp"
    assert settings.google_cloud_project == "demo-project"
    assert settings.environment == "local", "blank values fall back to the default"


def test_invalid_settings_are_rejected():
    with pytest.raises(ValidationError):
        Settings.from_env({"LAB_OPS_SESSION_BACKEND": "carrier-pigeon"})
    with pytest.raises(ValidationError):
        Settings.from_env({"LAB_OPS_REFUND_CONFIRMATION_THRESHOLD_USD": "-1"})
    with pytest.raises(ValidationError):
        Settings(unknown_option=True)
    with pytest.raises(ValidationError):
        Settings().fast_model = "mutated"


def test_get_settings_is_cached_until_cleared(monkeypatch):
    monkeypatch.setenv("LAB_OPS_FAST_MODEL", "first")
    get_settings.cache_clear()
    assert get_settings().fast_model == "first"
    monkeypatch.setenv("LAB_OPS_FAST_MODEL", "second")
    assert get_settings().fast_model == "first"
    get_settings.cache_clear()
    assert get_settings().fast_model == "second"


def test_settings_hold_no_credential_fields():
    # Token budgets (context_token_budget and similar) are sizes, not credentials.
    credential_like = re.compile(
        r"(?i)api_key|passw(or)?d|credential|private_key|secret_value"
        r"|(?:auth|access|bearer|refresh|id)_token"
    )
    assert [name for name in Settings.model_fields if credential_like.search(name)] == []
    assert credential_like.search("google_api_key") and credential_like.search("db_password")


# ------------------------------------------------------------------ secrets


def test_secret_id_mapping_matches_terraform_naming():
    assert secret_id_for("GOOGLE_API_KEY") == "lab-ops-google-api-key"
    main_tf = (REPO_ROOT / "terraform" / "main.tf").read_text(encoding="utf-8")
    variables_tf = (REPO_ROOT / "terraform" / "variables.tf").read_text(encoding="utf-8")
    assert "lab-ops-google-api-key" in main_tf + variables_tf
    assert "lab-ops-db-password" in main_tf + variables_tf


def test_secret_manager_is_preferred_when_enabled(log_events):
    calls = []

    def fetcher(project, secret_id):
        calls.append((project, secret_id))
        return "value-from-manager"

    value = get_secret(
        "GOOGLE_API_KEY",
        settings=SM_ENABLED,
        fetcher=fetcher,
        environ={"GOOGLE_API_KEY": "from-env"},
    )
    assert value == "value-from-manager"
    assert calls == [("demo-project", "lab-ops-google-api-key")]
    assert log_events[-1]["source"] == "secret_manager"


def test_environment_is_the_fallback_when_secret_manager_fails(log_events):
    def broken(_project, _secret_id):
        raise PermissionError("denied")

    value = get_secret(
        "GOOGLE_API_KEY",
        settings=SM_ENABLED,
        fetcher=broken,
        environ={"GOOGLE_API_KEY": "from-env"},
    )
    assert value == "from-env"
    assert log_events[0]["event"] == "secret_manager_unavailable"
    assert log_events[0]["error_type"] == "PermissionError"


def test_environment_is_used_when_the_secret_is_empty_in_secret_manager():
    value = get_secret(
        "GOOGLE_API_KEY",
        settings=SM_ENABLED,
        fetcher=lambda _project, _secret_id: "",
        environ={"GOOGLE_API_KEY": "from-env"},
    )
    assert value == "from-env"


@pytest.mark.parametrize(
    "settings",
    [Settings(), Settings(use_secret_manager=True), Settings(google_cloud_project="demo-project")],
    ids=["disabled", "no_project", "flag_off"],
)
def test_secret_manager_is_not_contacted_unless_enabled_with_a_project(settings):
    def must_not_run(_project, _secret_id):
        raise AssertionError("Secret Manager must not be contacted")

    value = get_secret(
        "GOOGLE_API_KEY",
        settings=settings,
        fetcher=must_not_run,
        environ={"GOOGLE_API_KEY": "from-env"},
    )
    assert value == "from-env"


def test_missing_secret_returns_the_default():
    assert get_secret("GOOGLE_API_KEY", settings=Settings(), environ={}) is None
    assert (
        get_secret("GOOGLE_API_KEY", settings=Settings(), environ={}, default="fallback")
        == "fallback"
    )


def test_explicit_secret_id_overrides_the_derived_one():
    calls = []
    get_secret(
        "LAB_OPS_DB_PASSWORD",
        secret_id="lab-ops-db-password",
        settings=SM_ENABLED,
        fetcher=lambda project, secret_id: calls.append(secret_id) or "x",
        environ={},
    )
    assert calls == ["lab-ops-db-password"]


def test_secret_values_never_appear_in_logs(log_events):
    marker = "super-sensitive-value-123"
    get_secret("GOOGLE_API_KEY", settings=SM_ENABLED, fetcher=lambda _p, _s: marker, environ={})
    get_secret("GOOGLE_API_KEY", settings=Settings(), environ={"GOOGLE_API_KEY": marker})
    assert log_events, "resolution should be logged"
    assert marker not in repr(log_events)


def test_hydrate_environment_only_fills_missing_variables():
    environ = {"ALREADY_SET": "keep-me"}
    hydrated = hydrate_environment(
        ["GOOGLE_API_KEY", "ALREADY_SET", "NOT_ANYWHERE"],
        settings=SM_ENABLED,
        fetcher=lambda _project, secret_id: {
            "lab-ops-google-api-key": "value-from-manager",
            "lab-ops-already-set": "must-not-overwrite",
        }.get(secret_id, ""),
        environ=environ,
    )
    assert hydrated == ["GOOGLE_API_KEY"]
    assert environ == {"ALREADY_SET": "keep-me", "GOOGLE_API_KEY": "value-from-manager"}


def test_hydrate_environment_is_a_no_op_without_secret_manager():
    environ: dict[str, str] = {}
    assert hydrate_environment(["GOOGLE_API_KEY"], settings=Settings(), environ=environ) == []
    assert environ == {}


def test_secret_manager_client_is_imported_lazily_and_asked_for_latest(monkeypatch):
    requests = []

    class FakeClient:
        def access_secret_version(self, request):
            requests.append(request)
            return SimpleNamespace(payload=SimpleNamespace(data=b"value-from-manager"))

    fake_module = SimpleNamespace(SecretManagerServiceClient=FakeClient)
    monkeypatch.setitem(sys.modules, "google.cloud.secretmanager", fake_module)
    import google.cloud

    monkeypatch.setattr(google.cloud, "secretmanager", fake_module, raising=False)

    assert (
        fetch_from_secret_manager("demo-project", "lab-ops-google-api-key") == "value-from-manager"
    )
    assert requests == [
        {"name": "projects/demo-project/secrets/lab-ops-google-api-key/versions/latest"}
    ]
    assert "secretmanager" not in vars(secrets_module), (
        "the client must not be a module-level import"
    )


# --------------------------------------------------------- repo hygiene


def test_repository_has_no_bare_prints_and_no_hardcoded_secrets():
    findings = ci_checks.check_repository(REPO_ROOT)
    assert [finding.render(REPO_ROOT) for finding in findings] == []


def test_print_check_finds_calls_but_ignores_strings_and_comments(tmp_path):
    source = tmp_path / "module.py"
    source.write_text(
        'message = "print(this is text)"  # print(in a comment)\n'
        "def show(value):\n"
        "    print(value)\n"
        "    return value\n",
        encoding="utf-8",
    )
    findings = ci_checks.find_print_calls(source)
    assert [(finding.line, finding.check) for finding in findings] == [(3, "no-print")]


def test_secret_check_finds_credentials_without_echoing_them(tmp_path):
    fake_key = "AI" + "za" + "Q" * 35
    leaked = tmp_path / "settings.yaml"
    leaked.write_text(f"gemini_key: {fake_key}\n", encoding="utf-8")
    assignment = tmp_path / "config.py"
    assignment.write_text('password = "' + "s3cr3t" * 4 + '"\n', encoding="utf-8")

    findings = ci_checks.check_repository(tmp_path)
    assert sorted((finding.path.name, finding.check) for finding in findings) == [
        ("config.py", "no-secrets"),
        ("settings.yaml", "no-secrets"),
    ]
    assert fake_key not in " ".join(finding.render(tmp_path) for finding in findings)
    assert ci_checks.main([str(tmp_path)]) == 1


def test_secret_check_allows_placeholders_and_marked_lines(tmp_path):
    fake_key = "AI" + "za" + "Q" * 35
    template = tmp_path / "template.py"
    template.write_text(
        'api_key = "your-api-key-goes-here"\n'
        'token = "${GITHUB_TOKEN_FROM_ENV}"\n'
        f'documented = "{fake_key}"  # pragma: allowlist secret\n',
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=\nLAB_OPS_DB_PASSWORD=\n", encoding="utf-8")
    assert ci_checks.check_repository(tmp_path) == []
    assert ci_checks.main([str(tmp_path)]) == 0


def test_hygiene_scan_skips_virtualenvs_and_caches(tmp_path):
    hidden = tmp_path / ".venv" / "lib"
    hidden.mkdir(parents=True)
    (hidden / "vendored.py").write_text("print('third party')\n", encoding="utf-8")
    assert ci_checks.check_repository(tmp_path) == []


def test_env_template_ships_without_secret_values():
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    assert values["GOOGLE_API_KEY"] == ""
    assert values["LAB_OPS_DB_PASSWORD"] == ""


def test_gitignore_excludes_secrets_and_local_state():
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", "!.env.example", "terraform/*.tfvars", "terraform/*.tfstate", "*.db"):
        assert pattern in ignored, pattern


def test_license_is_apache_2():
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject


@pytest.mark.parametrize(
    "relative_path",
    [
        "main.py",
        "pyproject.toml",
        "Dockerfile",
        "Makefile",
        ".env.example",
        ".gitignore",
        ".github/workflows/ci.yml",
        "terraform/versions.tf",
        "terraform/variables.tf",
        "terraform/main.tf",
        "terraform/outputs.tf",
        "tests/eval/data/test_config.json",
        "lab_ops_triage_agent/agent.py",
    ],
)
def test_required_project_files_exist(relative_path):
    assert (REPO_ROOT / relative_path).is_file(), relative_path


def test_readme_maps_all_19_rubric_criteria_to_files_that_exist():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    criteria = [
        "Comprehensive Tool Docstrings",
        "Descriptive Naming",
        "Explicit JSON Schemas",
        "Guided Error Handling",
        "Robust System Instructions",
        "History Compaction",
        "Persistent Session State",
        "Async Memory Operations",
        "Multi-Agent Patterns",
        "Strategic Model Routing",
        "Guardrails & Policy Plugins",
        "Human-in-the-Loop Hooks",
        "Structured JSON Logging",
        "Intent vs. Outcome Capture",
        "Distributed Tracing",
        "PII Redaction",
        "Automated Evaluation Suites",
        "Infrastructure as Code",
        "Secure Secret Management",
    ]
    assert len(criteria) == 19
    for title in criteria:
        assert title in readme, f"README does not map the criterion: {title}"

    linked = set(re.findall(r"\]\((?!https?://|#|mailto:)([^)#\s]+)", readme))
    assert linked, "README should link to the files that implement each criterion"
    missing = sorted(path for path in linked if not (REPO_ROOT / path).exists())
    assert missing == [], f"README links to files that do not exist: {missing}"

    for command in ("adk web", "adk run", "adk eval", "adk deploy agent_engine"):
        assert command in readme, f"README must document the Agent CLI command: {command}"
