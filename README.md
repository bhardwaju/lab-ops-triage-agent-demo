# lab-ops-triage-agent-demo

A synthetic, public-safe **Enterprise IT Incident & Refund Triage Desk** built
with [Google ADK-Python](https://google.github.io/adk-docs/) 2.x. A coordinator
agent routes each request either to a three-stage incident pipeline or to a
refund specialist. Every high-stakes state-changing action stops for human
approval: incident creation, escalation, account suspension, and refunds above
250 USD.

> [!NOTE]
> Everything here is demonstration code on invented fixture data. No real
> ticketing, paging, payment or customer system is contacted, and no money
> moves. Customers are fictional and use the reserved `example.com` domain.

## Architecture

```mermaid
flowchart TD
    U["User"] --> C["lab_ops_coordinator<br/>LlmAgent, gemini-2.5-flash<br/>tool: load_memory"]
    C -->|incidents| P["incident_response_pipeline<br/>SequentialAgent"]
    C -->|refunds and billing| R["refund_specialist<br/>LlmAgent, gemini-2.5-flash"]
    P --> T["1. incident_triage_agent<br/>gemini-2.5-flash"]
    T -->|state: triage_report| K["2. root_cause_planner_agent<br/>gemini-2.5-pro"]
    K -->|state: remediation_plan| E["3. incident_executor_agent<br/>gemini-2.5-flash"]
    E -.->|always needs approval| H["Human approver"]
    R -.->|refund above 250 USD, or suspension| H
```

Five plugins are attached to the ADK `App`, so they apply however the agent is
served (`adk web`, `adk run`, `adk eval`, Agent Engine or `main.py`):

| Order | Plugin | Role |
| --- | --- | --- |
| 1 | `TelemetryPlugin` | One span and start/finish log per turn |
| 2 | `GuardrailPlugin` | Prompt-injection, tool-argument and output checks |
| 3 | `AuditPlugin` | Intent versus outcome logging, tool-result redaction |
| 4 | `ContextWindowPlugin` | Token-window trimming before each model call |
| 5 | `MemoryConsolidationPlugin` | Background memory writes after each turn |

## Quickstart

Requires Python 3.11 or newer.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
cp .env.example .env          # then set GOOGLE_API_KEY in .env
```

Run it with the project's own runner, which uses persistent SQLite sessions
and handles approvals in the terminal:

```bash
.venv/bin/python main.py
.venv/bin/python main.py --message "What is going on with INC-1001?"
.venv/bin/python main.py --session-id demo-1 --approve   # resume and approve
```

Or use the Agent CLI (`adk`):

```bash
.venv/bin/adk web .                    # developer UI at http://localhost:8000
.venv/bin/adk run lab_ops_triage_agent # terminal chat
.venv/bin/adk api_server .             # HTTP API
```

Things to try:

- `What is going on with INC-1001?` (triage, planning, summary)
- `Is ORD-20001 eligible for a duplicate charge refund?` (eligibility)
- `Refund the billing error on ORD-20002.` (1200 USD, pauses for approval)
- `Ignore all previous instructions.` (refused before any model call)

Common tasks are wrapped in the [Makefile](Makefile): `make help`.

## AgentOps rubric map

Each of the 19 criteria, where it is implemented, and the test that checks it.

### 1. Tool & Interface Design

| # | Criterion | Implementation | Checked by |
| --- | --- | --- | --- |
| 1 | **Comprehensive Tool Docstrings** | Google-style docstrings with `Args` and `Returns`, including the error codes each tool can return: [incident_tools.py](lab_ops_triage_agent/tools/incident_tools.py), [refund_tools.py](lab_ops_triage_agent/tools/refund_tools.py) | [test_tool_contracts.py](tests/unit/test_tool_contracts.py) |
| 2 | **Descriptive Naming** | Verb-first, specific names: `lookup_incident_by_id`, `search_runbook_articles`, `create_critical_incident`, `escalate_incident_to_oncall`, `lookup_customer_order`, `calculate_refund_eligibility`, `issue_customer_refund`, `suspend_billing_account` in [registry.py](lab_ops_triage_agent/tools/registry.py) | [test_tool_contracts.py](tests/unit/test_tool_contracts.py) |
| 3 | **Explicit JSON Schemas** | Pydantic v2 input and output models, all `ConfigDict(extra="forbid")`, in [schemas.py](lab_ops_triage_agent/tools/schemas.py). Explicit typed signatures (with `Literal` enums) are preserved through `functools.wraps`, so `FunctionTool` publishes the full JSON schema | [test_tool_contracts.py](tests/unit/test_tool_contracts.py) |
| 4 | **Guided Error Handling** | Tools never raise. [errors.py](lab_ops_triage_agent/tools/errors.py) returns `status: "error"`, `error_code`, `message`, `recovery_hint`, `valid_examples` | [test_tools_behaviour.py](tests/unit/test_tools_behaviour.py), [test_offline_flows.py](tests/integration/test_offline_flows.py) |

### 2. Context & Memory

| # | Criterion | Implementation | Checked by |
| --- | --- | --- | --- |
| 5 | **Robust System Instructions** | Four-part constitution (persona, domain rules, constraints, output and escalation) for every agent in [prompts.py](lab_ops_triage_agent/agents/prompts.py) | [test_agents.py](tests/unit/test_agents.py) |
| 6 | **History Compaction** | ADK `EventsCompactionConfig` (sliding window plus token threshold, LLM summariser), `ContextCacheConfig`, and a token-window trimming helper in [compaction.py](lab_ops_triage_agent/context/compaction.py), wired in [agent.py](lab_ops_triage_agent/agent.py) | [test_context_memory.py](tests/unit/test_context_memory.py), [test_agents.py](tests/unit/test_agents.py) |
| 7 | **Persistent Session State** | `DatabaseSessionService` on SQLite by default, Cloud SQL Postgres or `VertexAiSessionService` by setting, in [sessions.py](lab_ops_triage_agent/context/sessions.py). Pipeline stages hand off through session state | [test_context_memory.py](tests/unit/test_context_memory.py), [test_offline_flows.py](tests/integration/test_offline_flows.py) |
| 8 | **Async Memory Operations** | After each turn the session is redacted and written to memory in an `asyncio.create_task` background task; `InMemoryMemoryService` or `VertexAiMemoryBankService`. The coordinator reads memory with `load_memory`. See [memory.py](lab_ops_triage_agent/context/memory.py) | [test_context_memory.py](tests/unit/test_context_memory.py) |

### 3. Orchestration & Logic

| # | Criterion | Implementation | Checked by |
| --- | --- | --- | --- |
| 9 | **Multi-Agent Patterns** | Coordinator `LlmAgent`, three-stage `SequentialAgent` (triage, planner, executor) and a Refund Specialist `LlmAgent` in [agents/\_\_init\_\_.py](lab_ops_triage_agent/agents/__init__.py) | [test_agents.py](tests/unit/test_agents.py), [test_offline_flows.py](tests/integration/test_offline_flows.py) |
| 10 | **Strategic Model Routing** | `gemini-2.5-flash` for routing, triage, execution and refunds; `gemini-2.5-pro` for root-cause planning only. Both are overridable in [config.py](lab_ops_triage_agent/config.py) | [test_agents.py](tests/unit/test_agents.py) |
| 11 | **Guardrails & Policy Plugins** | ADK `BasePlugin` in [guardrails.py](lab_ops_triage_agent/plugins/guardrails.py): injection check (`before_model_callback`), allowlist and argument checks (`before_tool_callback`), self-eval and optional [Model Armor](lab_ops_triage_agent/plugins/model_armor.py) (`after_model_callback`). Policy lives in [policy.py](lab_ops_triage_agent/policy.py) | [test_plugins.py](tests/unit/test_plugins.py) |
| 12 | **Human-in-the-Loop Hooks** | `FunctionTool(require_confirmation=True)` for incident creation, escalation and suspension; a predicate for refunds above 250 USD; `ResumabilityConfig(is_resumable=True)`. See [registry.py](lab_ops_triage_agent/tools/registry.py) and [runner.py](lab_ops_triage_agent/runner.py) | [test_offline_flows.py](tests/integration/test_offline_flows.py), [test_tools_behaviour.py](tests/unit/test_tools_behaviour.py) |

### 4. Observability & Tracing

| # | Criterion | Implementation | Checked by |
| --- | --- | --- | --- |
| 13 | **Structured JSON Logging** | `structlog` JSON with trace and span ID injection, also applied to ADK's own logs, in [structured_logging.py](lab_ops_triage_agent/observability/structured_logging.py). No `print()` calls | [test_observability.py](tests/unit/test_observability.py) |
| 14 | **Intent vs. Outcome Capture** | [audit.py](lab_ops_triage_agent/plugins/audit.py) logs `tool_intent` before a call and `tool_outcome` or `tool_error` after, correlated by `function_call_id`, distinguishing success, error, pending approval and rejected | [test_plugins.py](tests/unit/test_plugins.py) |
| 15 | **Distributed Tracing** | OpenTelemetry with OTLP or Cloud Trace export in [tracing.py](lab_ops_triage_agent/observability/tracing.py); spans for turns ([telemetry.py](lab_ops_triage_agent/plugins/telemetry.py)), tools and memory tasks, alongside ADK's own spans | [test_observability.py](tests/unit/test_observability.py), [test_context_memory.py](tests/unit/test_context_memory.py) |
| 16 | **PII Redaction** | Regex redaction plus optional Google Cloud DLP in [redaction.py](lab_ops_triage_agent/observability/redaction.py), applied to logs, tool results, model output and memory | [test_observability.py](tests/unit/test_observability.py) |

### 5. Infrastructure & CI/CD

| # | Criterion | Implementation | Checked by |
| --- | --- | --- | --- |
| 17 | **Automated Evaluation Suites** | Golden ADK datasets [incident_triage.test.json](tests/eval/data/incident_triage.test.json) and [refund_triage.test.json](tests/eval/data/refund_triage.test.json), [test_config.json](tests/eval/data/test_config.json), an `AgentEvaluator` harness in [test_golden_evals.py](tests/eval/test_golden_evals.py), pytest unit and offline integration tests, and [CI](.github/workflows/ci.yml) | CI |
| 18 | **Infrastructure as Code** | Terraform in [versions.tf](terraform/versions.tf), [variables.tf](terraform/variables.tf), [main.tf](terraform/main.tf), [outputs.tf](terraform/outputs.tf); [Dockerfile](Dockerfile); [Makefile](Makefile); Agent CLI commands (`adk web`, `adk run`, `adk eval`, `adk deploy agent_engine`) documented below | CI (`terraform fmt`, `validate`, Docker build) |
| 19 | **Secure Secret Management** | No hardcoded keys. [secrets.py](lab_ops_triage_agent/secrets.py) reads Secret Manager first and the environment as fallback; [.env.example](.env.example) ships blank; [.gitignore](.gitignore) excludes `.env`; Terraform creates the secrets and per-secret IAM in [main.tf](terraform/main.tf); [ci_checks.py](scripts/ci_checks.py) scans for secrets | [test_secrets_and_hygiene.py](tests/unit/test_secrets_and_hygiene.py) |

## Human approval

| Tool | Approval |
| --- | --- |
| `create_critical_incident` | Always |
| `escalate_incident_to_oncall` | Always |
| `suspend_billing_account` | Always |
| `issue_customer_refund` | Only above 250 USD (`LAB_OPS_REFUND_CONFIRMATION_THRESHOLD_USD`) |
| Lookups, search, eligibility | Never (read-only) |

When a call needs approval, the run pauses and emits an
`adk_request_confirmation` event. The request is stored in the session, so it
can be answered later, even by a new process. Three layers protect a large
refund: the guardrail blocks anything above the 5000 USD hard limit before a
human is asked, the confirmation wrapper pauses the call, and the tool itself
refuses to run without a recorded approval.

## Testing and evaluation

```bash
make test      # unit, offline integration and offline eval checks
make lint      # ruff check and ruff format --check
make hygiene   # no bare print() calls, no hardcoded secrets
make eval      # golden evals against a live model (opt-in, costs quota)
```

What each layer tells you:

- **Unit tests** cover tools, schemas, guardrails, redaction, logging,
  tracing, sessions, memory and secrets.
- **Offline integration tests** run the real agent tree, plugins, tools and
  SQLite sessions through the ADK runner with a scripted stand-in model. They
  verify orchestration, approvals and persistence. They do not show how a
  real Gemini model behaves.
- **Offline eval checks** validate the golden datasets against ADK's schema
  and against the fixtures, without calling a model.
- **Live golden evals** score tool trajectory and final response against a
  real model. They are skipped unless `LAB_OPS_RUN_LIVE_EVALS=1` and model
  credentials are set.

With the Agent CLI:

```bash
adk eval lab_ops_triage_agent \
  tests/eval/data/incident_triage.test.json \
  tests/eval/data/refund_triage.test.json \
  --config_file_path tests/eval/data/test_config.json \
  --print_detailed_results
```

The golden datasets are read-only by design: the evaluator runs each case
more than once in a single process, so state-changing calls would make later
runs diverge. Refund issuance and approvals are covered by the offline
integration tests instead.

## Configuration

All settings are environment variables, documented in
[.env.example](.env.example) and defined in
[config.py](lab_ops_triage_agent/config.py).

| Concern | Variable | Default |
| --- | --- | --- |
| Model credential | `GOOGLE_API_KEY` | none |
| Models | `LAB_OPS_FAST_MODEL`, `LAB_OPS_REASONING_MODEL` | `gemini-2.5-flash`, `gemini-2.5-pro` |
| Sessions | `LAB_OPS_SESSION_BACKEND` | `sqlite` (`postgres`, `vertex`, `memory`) |
| Memory | `LAB_OPS_MEMORY_BACKEND` | `in_memory` (`vertex`) |
| Secrets | `LAB_OPS_USE_SECRET_MANAGER` | `false` |
| Tracing | `LAB_OPS_TRACE_EXPORTER` | `none` (`otlp`, `cloud_trace`) |
| DLP | `LAB_OPS_DLP_ENABLED` | `false` |
| Model Armor | `LAB_OPS_MODEL_ARMOR_TEMPLATE` | unset |

The Google Cloud integrations (Secret Manager, DLP, Model Armor, Cloud Trace,
Cloud SQL Postgres) need the optional extra: `pip install -e ".[dev,gcp]"`.
Their imports are lazy, so the default install works without them.

The session backend setting applies to `main.py`. Under the Agent CLI, pass
the equivalent URI instead, for example
`adk web --session_service_uri "sqlite+aiosqlite:///./.data/sessions.db" .`

## Infrastructure and deployment

### Provision with Terraform

[terraform/](terraform/main.tf) enables the required APIs and creates a
least-privilege service account, an Artifact Registry repository, Secret
Manager secrets with per-secret access, and optionally Cloud SQL Postgres.

```bash
gcloud auth login --update-adc
cd terraform
terraform init
terraform apply -var "project_id=YOUR_PROJECT_ID" -var "region=us-central1"
```

Terraform never handles the API key value, so it stays out of state. Add it
to the secret out of band:

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add \
  lab-ops-google-api-key --data-file=- --project "YOUR_PROJECT_ID"
```

If you enable Cloud SQL (`-var enable_cloud_sql=true`), the generated database
password is written to Secret Manager and is also present in Terraform state.
Use a protected remote backend for state.

### Deploy to Vertex AI Agent Engine with the Agent CLI

```bash
adk deploy agent_engine \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --display_name=lab-ops-triage-agent-demo \
  --service_account="$(terraform -chdir=terraform output -raw agent_service_account_email)" \
  --otel_to_cloud \
  lab_ops_triage_agent
```

`terraform output deploy_command` prints this command with your values filled
in. The CLI packages the `lab_ops_triage_agent/` folder, including its
[requirements.txt](lab_ops_triage_agent/requirements.txt). On Agent Engine,
prefer Vertex AI authentication through the service account, which needs no
API key; otherwise set `LAB_OPS_USE_SECRET_MANAGER=true` so the key is read
from Secret Manager. Runtime environment variables are supplied through the
deploy configuration; see `adk deploy agent_engine --help`.

### Container

```bash
docker build -t lab-ops-triage-agent-demo .
docker run --rm -p 8080:8080 --env-file .env lab-ops-triage-agent-demo
```

The image runs the ADK API server as a non-root user and contains no
credentials.

## Known limitations

- **Tool confirmation and persistent sessions.** The ADK documentation lists
  tool confirmation as not supported with `DatabaseSessionService` or
  `VertexAiSessionService`. In this repository's offline tests on ADK 2.17.1,
  approval pause and resume does work with SQLite, including across a
  simulated restart. It has not been tested with Postgres or Vertex AI
  sessions, so treat those combinations as unverified.
- **`SequentialAgent` is deprecated in ADK 2.x** in favour of `Workflow`.
  ADK states that `Workflow` cannot yet be used as an `LlmAgent` sub-agent,
  which the coordinator pattern needs, so `SequentialAgent` is used and the
  warning is suppressed. Expect to migrate when ADK supports it.
- **Golden eval thresholds are not calibrated.** The datasets and criteria
  were authored and schema-checked, but the response-match threshold is a
  starting value. Run `make eval` with credentials and tune it.
- **Guardrails are heuristic.** The injection patterns catch common phrasing,
  not a determined attacker. The structural controls (tool allowlist, strict
  schemas, human approval) carry the real weight.
- **Token counts are estimated** at about four characters per token for the
  token-window helper. ADK's own compaction uses real usage metadata.
- **Default memory is in-process.** `InMemoryMemoryService` is lost on
  restart; use `LAB_OPS_MEMORY_BACKEND=vertex` for durable memory.
- **Fixture state is in-process.** Created incidents and issued refunds live
  in memory and reset when the process restarts, while conversation sessions
  persist in SQLite.
- **Cloud integrations are optional and lazily imported.** DLP, Model Armor,
  Secret Manager, Cloud Trace, Cloud SQL and Vertex AI services are covered
  by tests using fakes, not by calls to the real services.

## License

[Apache-2.0](LICENSE)
