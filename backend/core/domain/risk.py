from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from core.domain.graph import EntityRef
from core.domain.rollup import Rag
from core.domain.status import StatusSource


class RiskRuleId(StrEnum):
    FEATURE_NO_PR = "feature_no_pr"
    PR_AGE = "pr_age"
    STALE_WORK_ITEM = "stale_work_item"


class DriftFindingKind(StrEnum):
    """Continuous stated-vs-actual divergence ("watermelon") findings.

    Each kind compares a developer-stated status against hard signals
    (issue-tracker state + Git/PR facts). Distinct from :class:`RiskRuleId`,
    which scores signal-only staleness/age without a stated-status contrast.
    """

    SAID_DONE_NO_PR = "said_done_no_pr"
    CLAIMED_PROGRESS_NO_ACTIVITY = "claimed_progress_no_activity"
    GREEN_OVER_RED = "green_over_red"
    #: The issue tracker still shows an issue open after the merge request for it
    #: was merged: the tracker's stated state contradicts the code.
    MERGED_ISSUE_OPEN = "merged_issue_open"
    #: A check-in said an issue is in review, and no open merge request names it.
    SAID_IN_REVIEW_NO_MR = "said_in_review_no_mr"
    #: Two people's check-ins gave different ETAs for the same issue on one day.
    ETA_DISAGREEMENT = "eta_disagreement"
    #: The issue tracker shows an issue done while its code is red in CI: the
    #: branch its merge request went into, or the request itself while open.
    DONE_WITH_FAILING_BUILD = "done_with_failing_build"


class RiskFindingStatus(StrEnum):
    OPEN = "open"
    CLEARED = "cleared"


@dataclass(frozen=True, kw_only=True)
class RiskEvidence:
    identifier: str
    url: str | None = None
    url_is_user_supplied: bool = False


@dataclass(frozen=True, kw_only=True)
class RiskFinding:
    """A deterministic, signal-derived risk finding.

    Produced entirely from existing facts/graph state with no human input.
    Always shown alongside the owner's human-reported status, which it never
    rewrites, so divergence (human green, signal risk) is visible as a
    watermelon. An open ``pr_age`` finding whose merge request is still open
    and whose owner has no blocker on it also turns the owner's rollup cell
    amber (N3, :class:`OwnerDrift`).
    """

    tenant_id: str
    rule_id: RiskRuleId
    severity: Rag
    entity_ref: EntityRef
    workstream_id: str | None
    reason: str
    evidence: RiskEvidence
    age_days: int
    #: The rule's threshold in days, kept so severity can be re-derived against
    #: the finding's *current* age on read. ``None`` on findings recorded before
    #: it was stored, which keep the severity they were detected with.
    threshold_days: int | None
    detected_at: datetime
    status: RiskFindingStatus
    owner_id: str | None = None
    owner_status_summary: str | None = None
    owner_status_source: StatusSource | None = None
    owner_status_as_of: date | None = None
    owner_status_has_blockers: bool = False

    @property
    def is_watermelon(self) -> bool:
        """The owner's own status reads fine, with no relevant blocker, while a signal fires."""
        return (
            self.owner_status_source in (StatusSource.CONFIRMED, StatusSource.INFERRED)
            and not self.owner_status_has_blockers
            and self.owner_status_summary is not None
        )


@dataclass(frozen=True, kw_only=True)
class DriftFinding:
    """A continuous drift ("watermelon") finding.

    Produced by contrasting the owner's own stated status/confidence against
    hard signals already in the graph and fact store. Provider-neutral: carries
    no raw reply/DM content, only derived, sanitised fields safe for persona
    views. Shown alongside the stated status so the divergence is explicit; it
    never rewrites that status, but an open one on an issue turns the issue
    owner's rollup cell amber (N3, :class:`OwnerDrift`), ``green_over_red``
    excepted.
    """

    tenant_id: str
    kind: DriftFindingKind
    severity: Rag
    entity_ref: EntityRef
    workstream_id: str | None
    reason: str
    detected_at: datetime
    owner_id: str | None = None
    stated_source: StatusSource | None = None
    evidence: RiskEvidence | None = None
    child_entity_ref: EntityRef | None = None


@dataclass(frozen=True, kw_only=True)
class OwnerDrift:
    """An open drift signal on one issue, as its owner's rollup cell counts it (N3).

    The owner is the issue's assignee (a work item's ``owner_id``). The cell
    turns amber with ``reason``; the pods it counts in are the ones a blocker
    on the same issue would count in (``pod_ids``, a guess when
    ``unattributed``). Derived on every read, so a signal that clears stops
    counting at the next rollup.
    """

    owner_id: str
    issue_ref: EntityRef
    #: The issue as a reason names it: its tracker key, else its name.
    issue_label: str
    #: The drift kind (:class:`DriftFindingKind`) or risk rule (``pr_age``).
    kind: str
    #: One short line: "Signals disagree: CHK-17 merged but still open in Jira."
    reason: str
    pod_ids: tuple[str, ...] = ()
    unattributed: bool = False


@dataclass(frozen=True, kw_only=True)
class RiskThresholds:
    """Per-workstream thresholds; falls back to global defaults when unset."""

    feature_no_pr_days: int
    pr_age_days: int
    stale_days: int


@dataclass(frozen=True, kw_only=True)
class RiskProviderConfig:
    """Plain provider config values RiskService needs, decoupled from Settings.

    core/ must not import config.settings directly (enforced by import-linter),
    so callers in api/infra pass these primitives through instead of the
    Settings object itself.
    """

    jira_base_url: str | None = None
    github_base_url: str = "https://api.github.com"
    default_no_pr_days: int = 3
    default_pr_age_days: int = 3
    default_stale_days: int = 7
    # Drift/watermelon detection knobs.
    default_no_activity_days: int = 3
    done_states: tuple[str, ...] = ("done", "closed", "resolved", "merged")
