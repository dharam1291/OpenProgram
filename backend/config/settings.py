from __future__ import annotations

import ipaddress
import json
from datetime import time
from functools import lru_cache
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from core.domain.auth import Role
from core.domain.escalation import EscalationPolicy, default_escalation_policy
from core.domain.forecast import (
    MIN_SAMPLE_DAYS,
    ForecastSettingsError,
    validated_min_sample_days,
)
from core.domain.status import CheckInDefaults, CheckInSendSchedule, checkin_send_schedule

# The Fernet key committed to `.env.example`/`docker-compose.yml` for local bring-up.
# It is public, so it must never protect a shared (non-local) deployment.
DEFAULT_SECRET_KEY = "q6boIR1bNUZ-gozCYInhKglccJM7x11ysXmhquzIoUQ="

# Where a Settings with no database_url points: the database of the stack a developer
# runs on this machine (docker-compose publishes it here). Named so the tests can tell
# a test's own database from this one; see Settings.dbos_database_explicit.
DEFAULT_DATABASE_URL = "postgresql://openprogram:openprogram@localhost:5432/openprogram"

# The DBOS pool and sync-queue limits, named so the DBOS adapter's runtime config
# defaults to exactly what the settings default to, without reading the settings.
DEFAULT_DBOS_SYSTEM_POOL_SIZE = 10
DEFAULT_SYNC_QUEUE_CONCURRENCY = 4

# An investigation splits a question into at most this many steps: each runs its
# own tool loop, so the cap bounds what one question can cost.
MAX_ASK_INVESTIGATE_STEPS = 5

# A list setting as an environment writes it: comma-separated, a JSON array, or
# blank for none. NoDecode hands the raw text to the field's own validator;
# without it pydantic-settings parses the value as JSON first and refuses the rest.
StringList = Annotated[tuple[str, ...], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPENPROGRAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    environment: str = "local"
    tenant_id: str = "demo"
    runtime_mode: Literal["container", "memory"] = "container"
    cors_origins: StringList = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    )
    database_url: str = DEFAULT_DATABASE_URL
    # The one application pool each process (API, worker) shares between its
    # requests and every workflow step it runs. A caller waits up to the
    # timeout for a free connection; the pool never opens one past the max.
    # docs/ops/database-connections.md budgets these against max_connections.
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 10
    postgres_pool_timeout_seconds: float = 30.0
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 10
    heartbeat_schedule_id: str | None = None
    # The scheduled send of everyone's check-ins. Off removes the fan-out
    # schedule, and the reconcile schedule with it, since the catch-up would
    # otherwise ask everyone on its own; a pass already under way sends
    # nothing. An admin's dispatch of one member's check-in still works.
    checkin_fanout_enabled: bool = True
    checkin_fanout_schedule_id: str = "openprogram-checkin-fanout"
    checkin_fanout_cron: str = "30 9 * * 1-5"
    # The catch-up for the fan-out: after its local cutoff it asks anyone the
    # fan-out missed that day. Runs only while checkin_fanout_enabled is on too.
    checkin_reconcile_enabled: bool = True
    checkin_reconcile_schedule_id: str = "openprogram-checkin-reconcile"
    checkin_reconcile_cron: str = "*/15 * * * 1-5"
    checkin_reconcile_after_local_time: str = "09:45"
    checkin_reconcile_timezone: str | None = None
    # Fill the day from Jira for members the check-in never reached: with the
    # send off nobody was asked; with it on, a send that did not go through. It
    # sends nothing and has a schedule of its own, kept while this and the
    # tenant's switch (Admin › Check-ins, on by default) are both on; the
    # fan-out and reconcile switches never touch it.
    checkin_fill_enabled: bool = True
    checkin_fill_schedule_id: str = "openprogram-checkin-fill"
    # Every day of the week: a member's own check-in days decide.
    checkin_fill_cron: str = "*/15 * * * *"
    jira_sync_projects: StringList = ()
    github_sync_repos: StringList = ()
    calendar_sync_user_ids: StringList = ()
    calendar_sync_window_days: int = 1
    jira_sync_cron: str = "0 * * * *"
    # Each Jira sync also reads the history of the issues it saw change, as
    # issue_change facts: at most this many issues a sync target and tick (the
    # rest on the next tick; 0 reads no history). The first read of a target
    # goes back this many days.
    jira_changes_per_tick: int = 200
    jira_changes_backfill_days: int = 120
    github_sync_cron: str = "*/15 * * * *"
    calendar_sync_cron: str = "0 8 * * *"
    conversation_retention_days: int = 30
    conversation_purge_enabled: bool = True
    conversation_purge_cron: str = "0 3 * * *"
    conversation_purge_schedule_id: str = "openprogram-conversation-purge"
    slack_fast_ack_enabled: bool = True
    reply_debounce_seconds: int = 30
    reply_processing_max_retries: int = 5
    reply_processing_retry_backoff_seconds: float = 2.0
    inbound_events_sweeper_enabled: bool = True
    inbound_events_sweeper_schedule_id: str = "openprogram-inbound-events-sweeper"
    inbound_events_sweeper_cron: str = "*/5 * * * *"
    inbound_events_grace_seconds: int = 120
    # Hard threshold after which a still-stuck inbound burst is dead-lettered.
    inbound_events_dead_letter_seconds: int = 3600
    # Open dead-letters at or below this count keep /ready healthy.
    workflow_backlog_ready_threshold: int = 0
    checkin_fanout_concurrency: int = 10
    # When a check-in reply asks something of another person, DM that person about
    # the request: who asked, the kind and a short note, never the reply itself.
    # On by default; set OPENPROGRAM_CROSS_PERSON_AUTO_NOTIFY=false to record the
    # request for the requester and the board without messaging anyone.
    cross_person_auto_notify: bool = True
    # A counterpart DM that failed to send is retried by a scheduled pass, a
    # limited number of times with doubling waits, and then left visibly
    # un-notified. The schedule is registered only while this and
    # cross_person_auto_notify are both on; the pass sends nothing if either
    # has been switched off since.
    cross_person_notify_retry_enabled: bool = True
    cross_person_notify_retry_schedule_id: str = "openprogram-cross-person-notify-retry"
    cross_person_notify_retry_cron: str = "*/5 * * * *"
    # Attempts in total, the first send included.
    cross_person_notify_max_attempts: int = 5
    # Wait after the first failed attempt; each later wait doubles.
    cross_person_notify_retry_backoff_seconds: int = 300
    # System gate fallback default for issue-tracker write-back (OFF by default).
    # A persisted per-tenant override (admin-controlled) wins when present.
    jira_writeback_enabled: bool = False
    # Working days of history the delivery forecast needs before it gives its
    # 50% and 85% dates (3 to 60). An admin's per-tenant setting wins when saved.
    forecast_min_history_days: int = MIN_SAMPLE_DAYS
    directory_provider: str = "slack"
    chat_simulator_enabled: bool = False
    # Master switch for the local demo affordances -- today just persona
    # switching, which lets one browser act as any seeded person. Off by
    # default and refused outside a local dev-auth tenant, so it can never be
    # the reason a deployed console impersonates someone.
    demo_mode: bool = False
    directory_sync_cron: str = "0 */6 * * *"
    directory_sync_schedule_id: str = "openprogram-directory-sync"
    risk_assessment_cron: str = "*/30 * * * *"
    risk_default_no_pr_days: int = 3
    risk_default_pr_age_days: int = 3
    risk_default_stale_days: int = 7
    risk_run_default_local_time: str = "18:00"
    drift_scan_cron: str = "*/30 * * * *"
    # Rollups are the stored delivery history. Owning the write on a schedule
    # keeps the read paths read-only and stops history depending on who looked.
    rollup_cron: str = "15 * * * *"
    rollup_backfill_days: int = 14
    drift_no_activity_days: int = 3
    narrative_brief_enabled: bool = True
    # Chat delivery of briefs is explicitly out of scope for this pass; the flag
    # is a stub so the delivery path can be wired later without a settings churn.
    narrative_brief_chat_delivery_enabled: bool = False
    narrative_brief_daily_cron: str = "0 17 * * 1-5"
    narrative_brief_weekly_cron: str = "0 16 * * 5"
    narrative_brief_exec_cron: str = "0 16 * * 1"
    narrative_brief_daily_schedule_id: str = "openprogram-narrative-brief-daily"
    narrative_brief_weekly_schedule_id: str = "openprogram-narrative-brief-weekly"
    narrative_brief_exec_schedule_id: str = "openprogram-narrative-brief-exec"
    # Day reports: each report's own local time decides when it goes out; this
    # tick only checks which are due. Requirement snapshots are what the
    # reports and the console's requirements timeline read.
    day_report_enabled: bool = True
    day_report_dispatch_cron: str = "*/10 * * * *"
    day_report_dispatch_schedule_id: str = "openprogram-day-report-dispatch"
    delivery_snapshot_cron: str = "50 * * * *"
    delivery_snapshot_schedule_id: str = "openprogram-delivery-snapshot"
    # Reads changed requirements' Jira text for gate items and questions.
    gate_scan_enabled: bool = True
    gate_scan_cron: str = "40 * * * *"
    gate_scan_schedule_id: str = "openprogram-gate-scan"
    # Release readiness: each scope checked against the tenant's criteria every
    # hour, after the Jira sync (:00) and the gate scan (:40), on the sync queue.
    # The tenant's own switch decides whether a tick does anything.
    readiness_scan_enabled: bool = True
    readiness_scan_cron: str = "45 * * * *"
    readiness_scan_schedule_id: str = "openprogram-readiness-scan"
    # Jira hygiene: each scope's issues checked against the tenant's per-issue
    # rules, inside the readiness tick. Its own switch: readiness off doesn't stop
    # it, nor the other way round. The tenant's own switch decides as well.
    hygiene_scan_enabled: bool = True
    # Ask the language model for items in text with no headings (quotes only).
    gate_text_model_enabled: bool = True
    temporal_target: str = "localhost:7233"
    temporal_task_queue: str = "openprogram-foundation"
    temporal_schedule_id: str = "openprogram-heartbeat"
    temporal_heartbeat_interval_seconds: int = 60
    dbos_app_name: str = "openprogram"
    dbos_system_database_url: str | None = None
    # DBOS's own pool on its system database, per process (DBOS defaults to 20);
    # its notification listener holds one connection more, outside the pool.
    dbos_system_pool_size: int = DEFAULT_DBOS_SYSTEM_POOL_SIZE
    dbos_heartbeat_cron: str = "0 * * * * *"
    # How many Jira and Git sync workflows run at once, across every process.
    # The rest wait their turn in the openprogram_sync queue.
    sync_queue_concurrency: int = DEFAULT_SYNC_QUEUE_CONCURRENCY
    tenant_default_timezone: str = "UTC"
    checkin_reply_wait_seconds: int = 14400
    checkin_final_reply_wait_seconds: int = 28800
    checkin_max_clarifications: int = 2
    checkin_ack_enabled: bool = True
    escalation_enabled: bool = True
    escalation_scrum_master_enabled: bool = True
    escalation_manager_enabled: bool = True
    escalation_scrum_master_wait_seconds: int = 14400
    escalation_manager_wait_seconds: int = 14400
    outbound_dm_max_chars: int = 320
    recent_fact_lookback_days: int = 30
    chat_send_once_ttl_seconds: int = 86400
    litellm_base_url: str = "http://localhost:4000"
    litellm_api_key: str | None = None
    litellm_model: str = "gpt-4o-mini"
    llm_provider: str = "litellm"
    llm_max_tool_iterations: int = 3
    # A quick Ask's tool rounds before it must answer (ASK_MAX_TOOL_ITERATIONS in
    # core/application/ask_service.py says why five). The check-in agents keep
    # llm_max_tool_iterations.
    ask_max_tool_iterations: int = 5
    # Investigate, Ask's deep mode (core/application/ask_investigation.py): how
    # many steps a question is split into, how many tool rounds each step may
    # take, and how long the whole investigation may run before it is stopped.
    # Its model is the default one unless set.
    ask_investigate_max_steps: int = 3
    ask_investigate_max_tool_iterations: int = 6
    ask_investigate_timeout_seconds: int = 120
    ask_investigate_model: str | None = None
    embedding_dimension: int = 1536
    langfuse_host: str = "http://localhost:3001"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_project_id: str | None = None
    otel_exporter_otlp_endpoint: str | None = None
    chat_provider: str = "slack"
    issue_tracker_provider: str = "jira"
    vcs_provider: str = "github"
    calendar_provider: str = "google"
    workflow_provider: str = "dbos"
    slack_bot_token: str | None = None
    # How Slack delivers inbound events. "http" (default) is the Events API
    # Request URL at /webhooks/chat/slack (needs a public HTTPS endpoint and
    # slack_signing_secret); "socket" holds an outbound Socket Mode WebSocket
    # from the worker (needs slack_app_token, no public URL).
    slack_inbound_transport: Literal["socket", "http"] = "http"
    slack_app_token: str | None = None
    slack_signing_secret: str | None = None
    slack_signature_tolerance_seconds: int = 300
    slack_api_base_url: str = "https://slack.com/api"
    slack_retry_attempts: int = 3
    slack_retry_backoff_seconds: float = 0.25
    jira_base_url: str | None = None
    jira_email: str | None = None
    jira_api_token: str | None = None
    # Used only while the tenant has no Jira connection set up in admin.
    jira_deployment: Literal["cloud", "data_center"] = "cloud"
    jira_story_points_field: str | None = None
    jira_severity_field: str | None = None
    github_base_url: str = "https://api.github.com"
    github_token: str | None = None
    github_owner: str | None = None
    gitlab_base_url: str = "https://gitlab.com/api/v4"
    gitlab_token: str | None = None
    gitlab_namespace_id: str | None = None
    google_calendar_base_url: str = "https://www.googleapis.com/calendar/v3"
    google_calendar_token: str | None = None
    google_calendar_id: str | None = None
    redis_rate_limit_window_seconds: int = 1
    redis_rate_limit_max_events: int = 1
    secret_key: str = Field(default="", min_length=0)
    dev_principal_subject: str = "dev-user"
    dev_principal_roles: str = "admin"
    auth_provider: Literal["dev", "oidc_bff"] = "dev"
    oidc_issuer_url: str | None = None
    oidc_client_id: str | None = None
    oidc_client_secret: str | None = None
    oidc_scopes: StringList = ("openid", "profile", "email")
    auth_public_backend_url: str = "http://127.0.0.1:8000"
    auth_frontend_url: str = "http://localhost:5173"
    # The console's public address, for links in what OpenProgram sends out (the
    # day report's "Open in OpenProgram"). Unset, auth_frontend_url is used; a
    # local address is linked only when environment is 'local'.
    console_url: str | None = None
    auth_session_ttl_seconds: int = 7200
    auth_flow_state_ttl_seconds: int = 300
    auth_cookie_name: str = "openprogram_session"
    auth_csrf_cookie_name: str = "openprogram_csrf"
    auth_csrf_header_name: str = "x-csrf-token"
    auth_cookie_secure: bool = False
    auth_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    auth_allowed_return_paths: StringList = ("/",)
    auth_allowed_return_origins: StringList = ()
    oidc_role_claim_paths: StringList = (
        "realm_access.roles",
        "resource_access.<client_id>.roles",
        "groups",
        "roles",
    )
    oidc_role_map_json: str = (
        '{"admin":"admin","dev":"dev","developer":"dev","engineer":"dev",'
        '"po":"po","product_owner":"po","product-owner":"po",'
        '"sm":"sm","scrum_master":"sm","scrum-master":"sm",'
        '"mgr":"mgr","manager":"mgr","exec":"exec","executive":"exec"}'
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return tuple(str(item) for item in parsed)
            return tuple(item.strip() for item in stripped.split(",") if item.strip())
        if isinstance(value, list | tuple | set):
            return tuple(str(item) for item in value)
        return value

    @field_validator(
        "jira_sync_projects",
        "github_sync_repos",
        "calendar_sync_user_ids",
        "oidc_scopes",
        "auth_allowed_return_paths",
        "auth_allowed_return_origins",
        "oidc_role_claim_paths",
        mode="before",
    )
    @classmethod
    def parse_string_tuple(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return ()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return tuple(str(item).strip() for item in parsed if str(item).strip())
            return tuple(item.strip() for item in stripped.split(",") if item.strip())
        if isinstance(value, list | tuple | set):
            return tuple(str(item).strip() for item in value if str(item).strip())
        return value

    @field_validator("jira_sync_projects")
    @classmethod
    def validate_jira_sync_projects(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if item.count(":") > 2:
                raise ValueError(
                    "jira_sync_projects entries must be PROJECT, PROJECT:CONTAINER, "
                    "or PROJECT:CONTAINER:BOARD"
                )
            parts = item.split(":")
            project = parts[0].strip()
            if not project:
                raise ValueError("jira_sync_projects project key must not be empty")
            if len(parts) >= 2 and not parts[1].strip():
                raise ValueError("jira_sync_projects container id must not be empty")
            if len(parts) == 3 and not parts[2].strip():
                raise ValueError("jira_sync_projects board id must not be empty")
        return value

    @field_validator("chat_provider")
    @classmethod
    def validate_chat_provider(cls, value: str) -> str:
        allowed = {"slack", "fake", "mock_slack"}
        if value not in allowed:
            message = f"chat_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("directory_provider")
    @classmethod
    def validate_directory_provider(cls, value: str) -> str:
        allowed = {"slack", "fake", "mock_slack"}
        if value not in allowed:
            message = f"directory_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("issue_tracker_provider")
    @classmethod
    def validate_issue_tracker_provider(cls, value: str) -> str:
        allowed = {"jira", "fake"}
        if value not in allowed:
            message = f"issue_tracker_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("vcs_provider")
    @classmethod
    def validate_vcs_provider(cls, value: str) -> str:
        allowed = {"github", "gitlab", "fake"}
        if value not in allowed:
            message = f"vcs_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("calendar_provider")
    @classmethod
    def validate_calendar_provider(cls, value: str) -> str:
        allowed = {"google", "fake"}
        if value not in allowed:
            message = f"calendar_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        allowed = {"litellm", "fake"}
        if value not in allowed:
            message = f"llm_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("workflow_provider")
    @classmethod
    def validate_workflow_provider(cls, value: str) -> str:
        allowed = {"dbos", "temporal", "fake"}
        if value not in allowed:
            message = f"workflow_provider must be one of {sorted(allowed)}"
            raise ValueError(message)
        return value

    @field_validator("dbos_system_database_url", mode="before")
    @classmethod
    def empty_dbos_system_database_url_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("heartbeat_schedule_id", mode="before")
    @classmethod
    def empty_heartbeat_schedule_id_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("checkin_reconcile_timezone", mode="before")
    @classmethod
    def empty_checkin_reconcile_timezone_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_client_secret",
        mode="before",
    )
    @classmethod
    def empty_oidc_string_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "dbos_app_name",
        "dbos_heartbeat_cron",
        "checkin_fanout_schedule_id",
        "checkin_fanout_cron",
        "checkin_reconcile_schedule_id",
        "checkin_reconcile_cron",
        "checkin_reconcile_after_local_time",
        "checkin_fill_schedule_id",
        "checkin_fill_cron",
        "jira_sync_cron",
        "github_sync_cron",
        "calendar_sync_cron",
        "conversation_purge_cron",
        "conversation_purge_schedule_id",
        "inbound_events_sweeper_cron",
        "inbound_events_sweeper_schedule_id",
        "cross_person_notify_retry_cron",
        "cross_person_notify_retry_schedule_id",
        "directory_sync_cron",
        "directory_sync_schedule_id",
        "risk_assessment_cron",
        "risk_run_default_local_time",
        "drift_scan_cron",
        "rollup_cron",
        "narrative_brief_daily_cron",
        "narrative_brief_weekly_cron",
        "narrative_brief_exec_cron",
        "narrative_brief_daily_schedule_id",
        "narrative_brief_weekly_schedule_id",
        "narrative_brief_exec_schedule_id",
        "day_report_dispatch_cron",
        "day_report_dispatch_schedule_id",
        "delivery_snapshot_cron",
        "delivery_snapshot_schedule_id",
        "gate_scan_cron",
        "gate_scan_schedule_id",
        "readiness_scan_cron",
        "readiness_scan_schedule_id",
        "auth_public_backend_url",
        "auth_frontend_url",
        "auth_cookie_name",
        "auth_csrf_cookie_name",
        "auth_csrf_header_name",
        "oidc_role_map_json",
    )
    @classmethod
    def validate_non_empty_string(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value

    @field_validator("checkin_reconcile_after_local_time")
    @classmethod
    def validate_checkin_reconcile_after_local_time(cls, value: str) -> str:
        try:
            parsed = time.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                "checkin_reconcile_after_local_time must be HH:MM or HH:MM:SS"
            ) from exc
        if parsed.tzinfo is not None:
            raise ValueError("checkin_reconcile_after_local_time must be a local time")
        return value

    @field_validator("tenant_default_timezone", "checkin_reconcile_timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("value must be an IANA timezone") from exc
        return value

    @field_validator("console_url", mode="before")
    @classmethod
    def empty_console_url_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("auth_public_backend_url", "auth_frontend_url", "console_url")
    @classmethod
    def validate_absolute_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().rstrip("/")
        parts = urlsplit(stripped)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("value must be an absolute http(s) URL")
        return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))

    @field_validator("auth_allowed_return_paths")
    @classmethod
    def validate_return_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("auth_allowed_return_paths must not be empty")
        for item in value:
            if not item.startswith("/") or item.startswith("//"):
                raise ValueError("auth_allowed_return_paths entries must be absolute paths")
        return value

    @field_validator("auth_allowed_return_origins")
    @classmethod
    def validate_return_origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for item in value:
            parts = urlsplit(item.strip())
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise ValueError("auth_allowed_return_origins entries must be http(s) origins")
            normalized.append(urlunsplit((parts.scheme, parts.netloc, "", "", "")))
        return tuple(normalized)

    @field_validator("oidc_scopes")
    @classmethod
    def validate_oidc_scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if "openid" not in {item.lower() for item in value}:
            raise ValueError("oidc_scopes must include openid")
        return value

    @field_validator("oidc_role_claim_paths")
    @classmethod
    def validate_role_claim_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("oidc_role_claim_paths must not be empty")
        return value

    @field_validator("secret_key")
    @classmethod
    def validate_secret_key(cls, value: str) -> str:
        if len(value) != 44:
            raise ValueError("secret_key must be a 44-character Fernet key")
        return value

    @field_validator("forecast_min_history_days")
    @classmethod
    def validate_forecast_min_history_days(cls, value: int) -> int:
        try:
            return validated_min_sample_days(value)
        except ForecastSettingsError as exc:
            raise ValueError(f"forecast_min_history_days: {exc}") from exc

    @field_validator("embedding_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("embedding_dimension must be positive")
        return value

    @field_validator(
        "slack_retry_attempts",
        "redis_rate_limit_max_events",
        "postgres_pool_min_size",
        "postgres_pool_max_size",
        "dbos_system_pool_size",
        "sync_queue_concurrency",
        "redis_max_connections",
        "calendar_sync_window_days",
        "conversation_retention_days",
        "risk_default_no_pr_days",
        "risk_default_pr_age_days",
        "risk_default_stale_days",
        "auth_session_ttl_seconds",
        "auth_flow_state_ttl_seconds",
        "reply_processing_max_retries",
        "checkin_fanout_concurrency",
        "outbound_dm_max_chars",
        "recent_fact_lookback_days",
        "cross_person_notify_max_attempts",
        "jira_changes_backfill_days",
    )
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    @field_validator(
        "temporal_heartbeat_interval_seconds",
        "redis_rate_limit_window_seconds",
        "slack_signature_tolerance_seconds",
        "reply_debounce_seconds",
        "inbound_events_grace_seconds",
        "inbound_events_dead_letter_seconds",
        "chat_send_once_ttl_seconds",
        "cross_person_notify_retry_backoff_seconds",
        "ask_investigate_timeout_seconds",
    )
    @classmethod
    def validate_positive_seconds(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("seconds value must be positive")
        return value

    @field_validator("reply_processing_retry_backoff_seconds", "postgres_pool_timeout_seconds")
    @classmethod
    def validate_positive_backoff(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("seconds value must be positive")
        return value

    @field_validator(
        "checkin_reply_wait_seconds",
        "checkin_final_reply_wait_seconds",
        "escalation_scrum_master_wait_seconds",
        "escalation_manager_wait_seconds",
    )
    @classmethod
    def validate_non_negative_seconds(cls, value: int) -> int:
        if value < 0:
            raise ValueError("seconds value must be non-negative")
        return value

    @field_validator(
        "checkin_max_clarifications",
        "llm_max_tool_iterations",
        "ask_max_tool_iterations",
        "ask_investigate_max_tool_iterations",
        "jira_changes_per_tick",
    )
    @classmethod
    def validate_non_negative_count(cls, value: int) -> int:
        if value < 0:
            raise ValueError("count value must be non-negative")
        return value

    @field_validator("ask_investigate_max_steps")
    @classmethod
    def validate_investigate_steps(cls, value: int) -> int:
        if not 1 <= value <= MAX_ASK_INVESTIGATE_STEPS:
            raise ValueError(
                f"ask_investigate_max_steps must be between 1 and {MAX_ASK_INVESTIGATE_STEPS}"
            )
        return value

    @model_validator(mode="after")
    def validate_cross_field_settings(self) -> Self:
        if self.postgres_pool_max_size < self.postgres_pool_min_size:
            raise ValueError("postgres_pool_max_size must be >= postgres_pool_min_size")
        if self.heartbeat_schedule_id is None:
            object.__setattr__(self, "heartbeat_schedule_id", self.temporal_schedule_id)
        if self.auth_cookie_samesite == "none" and not self.auth_cookie_secure:
            raise ValueError("auth_cookie_secure must be true when auth_cookie_samesite is none")
        self._guard_shared_deployment()
        if self.auth_provider == "oidc_bff":
            missing = [
                name
                for name, value in (
                    ("oidc_issuer_url", self.oidc_issuer_url),
                    ("oidc_client_id", self.oidc_client_id),
                    ("oidc_client_secret", self.oidc_client_secret),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"OIDC BFF auth requires {', '.join(missing)}")
            issuer_parts = urlsplit(self.oidc_issuer_url or "")
            if issuer_parts.scheme not in {"http", "https"} or not issuer_parts.netloc:
                raise ValueError("oidc_issuer_url must be an absolute http(s) URL")
            if self.runtime_mode == "container" and not self.redis_url.strip():
                raise ValueError("redis_url is required for OIDC BFF container mode")
        _ = self.oidc_role_map
        return self

    def _guard_shared_deployment(self) -> None:
        """Fail startup when a non-local environment uses local-only credentials."""
        if self.demo_mode and not self.demo_mode_available:
            raise ValueError(
                "demo_mode enables acting as another person without authenticating and "
                "is refused unless environment='local' and auth_provider='dev'"
            )
        if self.environment == "local":
            return
        if self.auth_provider == "dev":
            raise ValueError(
                "auth_provider='dev' grants unauthenticated admin access and is refused "
                "when environment is not 'local' -- set auth_provider='oidc_bff'"
            )
        if self.secret_key == DEFAULT_SECRET_KEY:
            raise ValueError(
                "secret_key is the public default committed for local bring-up and is "
                "refused when environment is not 'local' -- provide a unique Fernet key"
            )

    @property
    def slack_socket_mode(self) -> bool:
        """Whether real Slack events arrive over Socket Mode instead of the webhook."""
        return self.chat_provider == "slack" and self.slack_inbound_transport == "socket"

    @property
    def demo_mode_available(self) -> bool:
        """Whether the demo affordances may be served at all.

        Requires the flag *and* a local dev-auth tenant: the dev provider is
        what makes an unauthenticated principal possible in the first place.
        """
        return self.demo_mode and self.environment == "local" and self.auth_provider == "dev"

    @property
    def dev_roles(self) -> frozenset[Role]:
        values = [item.strip().lower() for item in self.dev_principal_roles.split(",")]
        return frozenset(Role(value) for value in values if value)

    @property
    def oidc_role_map(self) -> dict[str, Role]:
        parsed = json.loads(self.oidc_role_map_json)
        if not isinstance(parsed, dict):
            raise ValueError("oidc_role_map_json must be a JSON object")
        role_map: dict[str, Role] = {}
        for raw_key, raw_value in parsed.items():
            key = str(raw_key).strip().lower()
            if not key:
                raise ValueError("oidc_role_map_json keys must not be empty")
            try:
                role = Role(str(raw_value).strip().lower())
            except ValueError as exc:
                raise ValueError(f"oidc_role_map_json maps {key!r} to an unknown role") from exc
            role_map[key] = role
        return role_map

    def auth_callback_url(self) -> str:
        return f"{self.auth_public_backend_url}/api/v1/auth/callback"

    @property
    def public_console_url(self) -> str | None:
        """The console's address for links that leave OpenProgram, or None to send none.

        console_url, else auth_frontend_url. Outside the local environment a
        local address (localhost, *.localhost, a loopback IP) is no link anyone
        who gets the message can open, so none is sent rather than that one.
        """
        url = self.console_url or self.auth_frontend_url
        if self.environment != "local" and _is_local_address(url):
            return None
        return url

    def frontend_logged_out_url(self) -> str:
        return f"{self.auth_frontend_url}/logged-out"

    def auth_login_url(self, return_url: str | None = None) -> str:
        from urllib.parse import urlencode

        query = urlencode({"return_url": return_url or "/"})
        return f"{self.auth_public_backend_url}/api/v1/auth/login?{query}"

    def safe_auth_return_url(self, value: str | None) -> str:
        fallback = self.auth_frontend_url
        if not value:
            return fallback
        raw = value.strip()
        if not raw:
            return fallback
        frontend_origin = _origin(self.auth_frontend_url)
        allowed_origins = {frontend_origin, *self.auth_allowed_return_origins}
        parsed = urlsplit(raw)
        if parsed.scheme or parsed.netloc:
            if parsed.scheme not in {"http", "https"}:
                return fallback
            origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
            if origin not in allowed_origins:
                return fallback
            path = parsed.path or "/"
            if not self._return_path_allowed(path):
                return fallback
            return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
        if not raw.startswith("/") or raw.startswith("//"):
            return fallback
        path = urlsplit(raw).path or "/"
        if not self._return_path_allowed(path):
            return fallback
        return f"{frontend_origin}{raw}"

    def _return_path_allowed(self, path: str) -> bool:
        return any(
            path == allowed or path.startswith(allowed.rstrip("/") + "/")
            for allowed in self.auth_allowed_return_paths
        )

    @property
    def resolved_dbos_system_database_url(self) -> str:
        return self.dbos_system_database_url or self.database_url

    @property
    def dbos_database_explicit(self) -> bool:
        """Whether this process was told which database DBOS runs on.

        A local process that fell back to the default URL would register its code as
        the application version of whatever database sits at that address, and that
        is the developer's own running stack: its scheduled runs wait for a version
        no worker runs. DBOS refuses to launch then. Set through the environment,
        a .env file or the constructor, the URL counts even when it spells the
        default: a person named it. A deployed environment sets everything itself
        and is not second-guessed here.
        """
        return (
            self.environment != "local"
            or self.dbos_system_database_url is not None
            or "database_url" in self.model_fields_set
        )

    @property
    def resolved_heartbeat_schedule_id(self) -> str:
        return self.heartbeat_schedule_id or self.temporal_schedule_id

    @property
    def resolved_checkin_reconcile_timezone(self) -> str:
        return self.checkin_reconcile_timezone or self.tenant_default_timezone

    @property
    def default_llm_model(self) -> str:
        return self.litellm_model

    @property
    def ask_investigate_llm_model(self) -> str:
        return self.ask_investigate_model or self.default_llm_model

    def checkin_send_schedule(self) -> CheckInSendSchedule:
        """When the bot asks everyone: the fan-out schedule, read in UTC, or off."""
        return checkin_send_schedule(self.checkin_fanout_cron, enabled=self.checkin_fanout_enabled)

    def checkin_defaults(self) -> CheckInDefaults:
        """The team defaults a member's check-in follows for anything not set for them."""
        return CheckInDefaults(
            timezone=self.tenant_default_timezone,
            reply_wait_seconds=self.checkin_reply_wait_seconds,
            final_reply_wait_seconds=self.checkin_final_reply_wait_seconds,
        )

    def escalation_policy(self) -> EscalationPolicy:
        """Resolve the tenant-default escalation ladder from settings."""
        if not self.escalation_enabled:
            return EscalationPolicy(steps=())
        return default_escalation_policy(
            developer_wait_seconds=self.checkin_reply_wait_seconds,
            scrum_master_wait_seconds=self.escalation_scrum_master_wait_seconds,
            manager_wait_seconds=self.escalation_manager_wait_seconds,
            escalate_to_scrum_master=self.escalation_scrum_master_enabled,
            escalate_to_manager=self.escalation_manager_enabled,
        )


def _origin(value: str) -> str:
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _is_local_address(url: str) -> bool:
    """Whether the URL names this machine: localhost, *.localhost, a loopback IP or 0.0.0.0."""
    host = (urlsplit(url).hostname or "").rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
