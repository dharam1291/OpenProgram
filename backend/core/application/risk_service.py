from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta

from core.application.blocker_resolution import BlockerResolutionService, ResolvedBlocker
from core.application.build_sync import BUILD_FACT_SOURCE, failing_builds
from core.application.checkin_drift import (
    CHECKIN_DRIFT_FACT_SOURCE,
    COMMIT_FACT_SOURCE,
    ETA_STATED,
    SAID_IN_REVIEW_NO_MR,
    checkin_drift_signals,
    code_work_keys,
    issue_workers,
    member_roles,
)
from core.application.merge_request_links import (
    MERGE_REQUEST_FACT_SOURCE,
    is_open_merge_request,
    merge_request_label,
    merge_requests_by_issue_key,
)
from core.application.person_names import member_names
from core.application.proof_links import pull_request_evidence
from core.domain.errors import GraphNotFound
from core.domain.graph import (
    EdgeKind,
    EntityRef,
    FactEvent,
    GraphEdge,
    GraphNode,
    JsonScalar,
    NodeKind,
)
from core.domain.risk import (
    DriftFinding,
    DriftFindingKind,
    OwnerDrift,
    RiskEvidence,
    RiskFinding,
    RiskFindingStatus,
    RiskProviderConfig,
    RiskRuleId,
    RiskThresholds,
)
from core.domain.rollup import NodeStatus, Rag
from core.domain.status import DeveloperStatus, StatusSource
from core.ports.repositories import (
    GraphRepository,
    RollupRepository,
    StatusRepository,
    TimeSeriesRepository,
)

ACTIVE_WORK_ITEM_STATES = {"proposed", "in_progress", "in_review", "blocked"}
RISK_FACT_SOURCE = "risk"
DRIFT_FACT_SOURCE = "drift"
#: When each drift finding was first seen and when it cleared, one fact per change:
#: written by the scheduled drift scan, so a finding's age on Early warnings is real.
DRIFT_SEEN_FACT_SOURCE = "drift_seen"
_RISK_FACT_SCAN_LIMIT = 5000
# Stated-status confidences presented as "green"/positive; a hard-signal
# contradiction against one of these is a watermelon worth downgrading.
_GREEN_STATUS_SOURCES = {StatusSource.CONFIRMED, StatusSource.INFERRED}
_VCS_FACT_SOURCES = ("vcs_pull_request", "vcs_commit")
# Merged today is not yet drift: the issue sync runs hourly, the VCS sync every
# 15 minutes, so for a while the merge is known before the tracker update is.
_MERGED_ISSUE_GRACE_DAYS = 1


@dataclass(frozen=True, kw_only=True)
class RiskAssessmentDelta:
    project_id: str
    as_of: date
    open_findings: tuple[RiskFinding, ...]
    newly_opened: tuple[RiskFinding, ...]
    newly_cleared: tuple[RiskFinding, ...]


@dataclass(frozen=True, kw_only=True)
class DriftScanResult:
    project_id: str
    as_of: date
    findings: tuple[DriftFinding, ...]
    findings_recorded: int
    statuses_downgraded: int


class RiskService:
    """Deterministic, signal-derived risk detection.

    Reads only facts and graph state already produced by the existing
    (polled) sync/fact pipeline -- no new ingestion. Findings are always
    shown next to the owner's own human-reported status, and the open ones on
    an owner's issues turn that owner's rollup cell amber (``owner_drift``,
    N3); only ``said_done_no_pr`` and ``claimed_progress_no_activity`` ever
    rewrite a stored status (the drift scan).
    """

    def __init__(
        self,
        *,
        graph_repository: GraphRepository,
        time_series_repository: TimeSeriesRepository,
        status_repository: StatusRepository,
        blocker_resolution: BlockerResolutionService,
        provider_config: RiskProviderConfig | None = None,
        rollup_repository: RollupRepository | None = None,
    ) -> None:
        self._graph_repository = graph_repository
        self._time_series_repository = time_series_repository
        self._status_repository = status_repository
        # Scopes "does the owner have blockers?" to the work item at hand so a
        # disclosed blocker on an unrelated item no longer masks a watermelon.
        self._blocker_resolution = blocker_resolution
        self._provider_config = provider_config or RiskProviderConfig()
        # Optional: only needed for the ``green_over_red`` drift check, which
        # reads rollup RAG. Absent in signal-only risk-assessment callers.
        self._rollup_repository = rollup_repository

    # ---- read APIs (risk board) -----------------------------------------

    async def project_risks(
        self, tenant_id: str, project_id: str, as_of: date
    ) -> list[RiskFinding]:
        await self._ensure_project(tenant_id, project_id, as_of)
        requests = self._merge_requests(tenant_id, as_of)
        findings = await self._load_open_findings(
            tenant_id, project_id=project_id, as_of=as_of, requests=requests
        )
        return await self._without_settled_requests(findings, requests)

    async def portfolio_risks(self, tenant_id: str, as_of: date) -> list[RiskFinding]:
        requests = self._merge_requests(tenant_id, as_of)
        findings = await self._load_open_findings(
            tenant_id, project_id=None, as_of=as_of, requests=requests
        )
        return await self._without_settled_requests(findings, requests)

    async def _without_settled_requests(
        self, findings: list[RiskFinding], requests: _MergeRequests
    ) -> list[RiskFinding]:
        """Open findings, less ``pr_age`` ones whose merge request has merged or closed since.

        A finding is re-assessed once a day, but the merge request is synced
        every 15 minutes: an ageing request that merged at noon is no longer
        waiting on anyone, so neither the Signals list nor its owner's rollup
        cell (``owner_drift``) counts it after the next sync. A request whose
        latest fact is unknown keeps its finding.
        """
        if not any(finding.rule_id is RiskRuleId.PR_AGE for finding in findings):
            return findings
        latest = await requests.latest()
        return [
            finding
            for finding in findings
            if finding.rule_id is not RiskRuleId.PR_AGE
            or (fact := latest.get(_pull_request_ref(finding))) is None
            or is_open_merge_request(fact)
        ]

    async def _latest_merge_requests(self, tenant_id: str) -> dict[tuple[str, str], FactEvent]:
        """The latest fact of every synced merge request, by ``(repo, id)``."""
        return await _latest_merge_requests(self._time_series_repository, tenant_id)

    def _merge_requests(self, tenant_id: str, as_of: date) -> _MergeRequests:
        return _MergeRequests(
            graph_repository=self._graph_repository,
            time_series_repository=self._time_series_repository,
            tenant_id=tenant_id,
            as_of=as_of,
        )

    # ---- drift / watermelon read APIs -----------------------------------

    async def project_drift(
        self, tenant_id: str, project_id: str, as_of: date
    ) -> list[DriftFinding]:
        """The project's drift findings, each ``detected_at`` when it was first seen."""
        await self._ensure_project(tenant_id, project_id, as_of)
        findings = await self._detect_project_drift(tenant_id, project_id, as_of)
        seen = await self._drift_seen(tenant_id, as_of)
        return [_first_seen(finding, project_id, seen) for finding in findings]

    async def portfolio_drift(self, tenant_id: str, as_of: date) -> list[DriftFinding]:
        projects = await self._graph_repository.list_nodes(tenant_id, NodeKind.PROJECT, as_of=as_of)
        by_project = await self.drift_by_project(
            tenant_id, [project.id for project in projects], as_of
        )
        return [finding for findings in by_project.values() for finding in findings]

    async def drift_by_project(
        self, tenant_id: str, project_ids: Sequence[str], as_of: date
    ) -> dict[str, list[DriftFinding]]:
        """Each project's drift findings, first seen when the scan first recorded them."""
        seen = await self._drift_seen(tenant_id, as_of)
        return {
            project_id: [
                _first_seen(finding, project_id, seen)
                for finding in await self._detect_project_drift(tenant_id, project_id, as_of)
            ]
            for project_id in project_ids
        }

    async def risks_by_project(
        self, tenant_id: str, as_of: date
    ) -> dict[str | None, list[RiskFinding]]:
        """The open risk findings by the project each was assessed in (None: not recorded).

        The portfolio list's findings (``portfolio_risks``), read once, with the
        project their fact names, for a read that groups them per project.
        """
        requests = self._merge_requests(tenant_id, as_of)
        facts = await self._time_series_repository.list_recent_facts(
            tenant_id, sources=(RISK_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
        )
        found: dict[str | None, list[RiskFinding]] = {}
        for project_id in sorted(
            {_payload_str(fact.payload, "project_id") for fact in facts},
            key=lambda value: value or "",
        ):
            findings = await self._load_open_findings(
                tenant_id,
                project_id=project_id,
                as_of=as_of,
                requests=requests,
                facts=[
                    fact for fact in facts if _payload_str(fact.payload, "project_id") == project_id
                ],
            )
            if findings:
                found[project_id] = await self._without_settled_requests(findings, requests)
        return found

    async def drift_seen_since(self, tenant_id: str, as_of: date) -> date | None:
        """The first day the scan recorded when a drift finding was first seen: an age
        that starts on it is "seen since" that day, not known to be that old. None
        before the first scan recorded one."""
        seen = await self._drift_seen(tenant_id, as_of)
        return min((fact.observed_at.date() for fact in seen.facts), default=None)

    async def _drift_seen(self, tenant_id: str, as_of: date) -> _DriftSeen:
        cutoff = datetime.combine(as_of + timedelta(days=1), time.min, tzinfo=UTC)
        facts = [
            fact
            for fact in await self._time_series_repository.list_recent_facts(
                tenant_id, sources=(DRIFT_SEEN_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
            )
            if fact.observed_at < cutoff
        ]
        return _DriftSeen(facts=tuple(facts))

    # ---- drift on its owner's rollup cell (N3) ---------------------------

    async def owner_drift(self, tenant_id: str, as_of: date) -> dict[str, tuple[OwnerDrift, ...]]:
        """Each owner's open drift signals on ``as_of``, for their rollup cell (N3).

        The signals are the ones the Signals list shows, read the same way:
        every project's drift findings but ``green_over_red`` (read from the
        stored rollup, and about a workstream rather than an issue anyone
        owns), and the open ``pr_age`` risks whose merge request is still open
        (``_without_settled_requests``). ``merged_issue_open`` keeps its grace
        day and ``said_in_review_no_mr`` counts only code work (N26), as the
        drift read decides. A signal counts for the issue's assignee -- a work
        item's ``owner_id`` -- and for nobody when the issue has none. A
        ``pr_age`` risk sits on the issues its merge request names, matched
        by ``merge_request_links``, and counts only while the owner has
        disclosed no blocker on that issue. Each is placed in the pods a
        blocker on the issue would count in. Read on every rollup, so a signal
        that clears stops counting at the next one.
        """
        nodes_by_id = {
            node.id: node
            for node in await self._graph_repository.list_nodes(tenant_id, as_of=as_of)
        }
        assignees: dict[str, set[str]] = {}
        for edge in await self._graph_repository.list_edges(tenant_id, kind=EdgeKind.ASSIGNED_TO):
            if edge.is_active_on(as_of):
                assignees.setdefault(edge.to_node_id, set()).add(edge.from_node_id)
        tracker = "Jira" if self._provider_config.jira_base_url else "the issue tracker"
        found: dict[tuple[str, str, str], tuple[EntityRef, str]] = {}
        projects = sorted(node.id for node in nodes_by_id.values() if node.kind is NodeKind.PROJECT)
        for project_id in projects:
            for finding in await self._detect_project_drift(
                tenant_id, project_id, as_of, green_over_red=False
            ):
                owner_id = finding.owner_id
                issue = nodes_by_id.get(finding.entity_ref.id)
                if owner_id is None or not _owns(owner_id, finding.entity_ref, issue, assignees):
                    continue
                label = _issue_label(issue, finding.entity_ref.id)
                found.setdefault(
                    (owner_id, finding.kind.value, finding.entity_ref.id),
                    (finding.entity_ref, _drift_reason(finding.kind, label, tracker)),
                )
        for key, value in (
            await self._pull_request_drift(tenant_id, as_of, nodes_by_id, assignees)
        ).items():
            found.setdefault(key, value)
        placements: dict[tuple[str, str], tuple[tuple[str, ...], bool]] = {}
        by_owner: dict[str, list[OwnerDrift]] = {}
        for (owner_id, kind, issue_id), (issue_ref, reason) in found.items():
            if (owner_id, issue_id) not in placements:
                placements[(owner_id, issue_id)] = await self._blocker_resolution.issue_placement(
                    tenant_id, owner_id, issue_id, as_of
                )
            pod_ids, unattributed = placements[(owner_id, issue_id)]
            by_owner.setdefault(owner_id, []).append(
                OwnerDrift(
                    owner_id=owner_id,
                    issue_ref=issue_ref,
                    issue_label=_issue_label(nodes_by_id.get(issue_id), issue_id),
                    kind=kind,
                    reason=reason,
                    pod_ids=pod_ids,
                    unattributed=unattributed,
                )
            )
        return {
            owner_id: tuple(sorted(signals, key=lambda item: (item.issue_label, item.kind)))
            for owner_id, signals in by_owner.items()
        }

    async def _pull_request_drift(
        self,
        tenant_id: str,
        as_of: date,
        nodes_by_id: Mapping[str, GraphNode],
        assignees: Mapping[str, set[str]],
    ) -> dict[tuple[str, str, str], tuple[EntityRef, str]]:
        """The open ``pr_age`` risks, on their issues' owners: ``owner_drift``'s second half."""
        findings = [
            finding
            for finding in await self.portfolio_risks(tenant_id, as_of)
            if finding.rule_id is RiskRuleId.PR_AGE
        ]
        if not findings:
            return {}
        latest = await self._latest_merge_requests(tenant_id)
        task_keys = {node.id for node in nodes_by_id.values() if node.kind is NodeKind.TASK}
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]] = {}
        found: dict[tuple[str, str, str], tuple[EntityRef, str]] = {}
        for finding in findings:
            fact = latest.get(_pull_request_ref(finding))
            owned: list[tuple[str, GraphNode]] = []
            item = nodes_by_id.get(finding.entity_ref.id)
            if finding.entity_ref.kind is NodeKind.WORK_ITEM and item is not None:
                item_owner = _string_metadata(item, "owner_id")
                owned = [(item_owner, item)] if item_owner is not None else []
            elif fact is not None:
                for key in sorted(merge_requests_by_issue_key([fact], task_keys)):
                    owned.extend(
                        (owner_id, nodes_by_id[key]) for owner_id in sorted(assignees.get(key, ()))
                    )
            request = merge_request_label(fact) if fact is not None else finding.evidence.identifier
            for owner_id, issue in owned:
                if await self._owner_has_relevant_blockers(
                    tenant_id, owner_id, frozenset({issue.id}), as_of, blocker_cache
                ):
                    continue
                found.setdefault(
                    (owner_id, RiskRuleId.PR_AGE.value, issue.id),
                    (
                        issue.ref,
                        f"Signals disagree: {_issue_label(issue, issue.id)} has a merge request "
                        f"open {finding.age_days} days ({request}).",
                    ),
                )
        return found

    # ---- drift scan + persistence (scheduled openprogram_drift_scan) ----

    async def scan_and_record_drift(
        self, tenant_id: str, project_id: str, as_of: date
    ) -> DriftScanResult:
        await self._ensure_project(tenant_id, project_id, as_of)
        findings = await self._detect_project_drift(tenant_id, project_id, as_of)
        for finding in findings:
            await self._append_drift_fact(finding, project_id, as_of)
        await self._record_drift_seen(tenant_id, project_id, findings, as_of)
        downgraded = await self._enrich_contradicted_confidence(tenant_id, findings, as_of)
        return DriftScanResult(
            project_id=project_id,
            as_of=as_of,
            findings=tuple(findings),
            findings_recorded=len(findings),
            statuses_downgraded=downgraded,
        )

    # ---- assessment + persistence (per-project EOD workflow) -----------

    async def assess_and_persist_project(
        self,
        tenant_id: str,
        project_id: str,
        as_of: date,
    ) -> RiskAssessmentDelta:
        await self._ensure_project(tenant_id, project_id, as_of)
        current = await self._assess_project(tenant_id, project_id, as_of)
        previous = await self._load_open_findings(tenant_id, project_id=project_id, as_of=as_of)
        return await self._persist_delta(tenant_id, project_id, previous, current, as_of)

    # ---- assessment (pure scoring) ---------------------------------------

    async def _assess_project(  # noqa: C901
        self,
        tenant_id: str,
        project_id: str,
        as_of: date,
    ) -> list[RiskFinding]:
        nodes = await self._graph_repository.list_nodes(tenant_id, as_of=as_of)
        nodes_by_id = {node.id: node for node in nodes}
        edges = [
            edge
            for edge in await self._graph_repository.list_edges(tenant_id, kind=EdgeKind.CONTAINS)
            if edge.is_active_on(as_of)
        ]

        workstream_ids = [
            edge.to_node_id
            for edge in edges
            if edge.from_node_id == project_id
            and nodes_by_id.get(edge.to_node_id) is not None
            and nodes_by_id[edge.to_node_id].kind is NodeKind.WORKSTREAM
        ]

        owner_cache: dict[str, DeveloperStatus | None] = {}
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]] = {}
        thresholds_by_workstream_id: dict[str | None, RiskThresholds] = {
            None: self._default_thresholds()
        }
        workstream_by_repo_and_pr: dict[
            tuple[str, str], tuple[GraphNode | None, GraphNode | None]
        ] = {}
        findings: list[RiskFinding] = []

        for workstream_id in workstream_ids:
            workstream = nodes_by_id.get(workstream_id)
            thresholds = self._thresholds_for_workstream(workstream)
            thresholds_by_workstream_id[workstream_id] = thresholds
            work_items = [
                nodes_by_id[edge.to_node_id]
                for edge in edges
                if edge.from_node_id == workstream_id
                and nodes_by_id.get(edge.to_node_id) is not None
                and nodes_by_id[edge.to_node_id].kind is NodeKind.WORK_ITEM
            ]
            findings.extend(
                await self._work_item_findings(
                    tenant_id, workstream, work_items, thresholds, as_of, owner_cache, blocker_cache
                )
            )
            for item in work_items:
                repo = _string_metadata(item, "repo")
                pr_id = _string_metadata(item, "pr_id")
                if repo and pr_id:
                    workstream_by_repo_and_pr[(repo, pr_id)] = (item, workstream)

        repo_scope = self._project_repo_scope(project_id, nodes_by_id, edges)
        findings.extend(
            await self._pr_age_findings(
                tenant_id,
                repo_scope,
                workstream_by_repo_and_pr,
                thresholds_by_workstream_id,
                as_of,
                owner_cache,
                blocker_cache,
                task_keys={node.id for node in nodes if node.kind is NodeKind.TASK},
            )
        )
        return findings

    async def _work_item_findings(
        self,
        tenant_id: str,
        workstream: GraphNode | None,
        work_items: list[GraphNode],
        thresholds: RiskThresholds,
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
    ) -> list[RiskFinding]:
        findings: list[RiskFinding] = []
        for item in work_items:
            state = _string_metadata(item, "state") or "proposed"
            if state not in ACTIVE_WORK_ITEM_STATES:
                continue
            item_type = _string_metadata(item, "item_type") or "feature"
            pr_id = _string_metadata(item, "pr_id")
            reference_at = _datetime_metadata(item, "last_transition_at") or _datetime_metadata(
                item, "created_at"
            )
            age_days = _age_days(reference_at, as_of)
            if age_days is None:
                continue
            owner_id = _string_metadata(item, "owner_id")

            if item_type == "feature" and not pr_id and age_days >= thresholds.feature_no_pr_days:
                findings.append(
                    await self._build_finding(
                        tenant_id=tenant_id,
                        rule_id=RiskRuleId.FEATURE_NO_PR,
                        threshold_days=thresholds.feature_no_pr_days,
                        entity_ref=item.ref,
                        issue_ids=frozenset({item.id}),
                        workstream_id=workstream.id if workstream is not None else None,
                        reason=(
                            f"{item.name} has been active for {_days(age_days)} "
                            "with no linked pull request."
                        ),
                        evidence=RiskEvidence(identifier=item.id),
                        age_days=age_days,
                        owner_id=owner_id,
                        as_of=as_of,
                        owner_cache=owner_cache,
                        blocker_cache=blocker_cache,
                    )
                )
            if age_days >= thresholds.stale_days:
                findings.append(
                    await self._build_finding(
                        tenant_id=tenant_id,
                        rule_id=RiskRuleId.STALE_WORK_ITEM,
                        threshold_days=thresholds.stale_days,
                        entity_ref=item.ref,
                        issue_ids=frozenset({item.id}),
                        workstream_id=workstream.id if workstream is not None else None,
                        reason=f"{item.name} has had no state change in {_days(age_days)}.",
                        evidence=RiskEvidence(identifier=item.id),
                        age_days=age_days,
                        owner_id=owner_id,
                        as_of=as_of,
                        owner_cache=owner_cache,
                        blocker_cache=blocker_cache,
                    )
                )
        return findings

    async def _pr_age_findings(
        self,
        tenant_id: str,
        repo_scope: set[str],
        workstream_by_repo_and_pr: Mapping[
            tuple[str, str], tuple[GraphNode | None, GraphNode | None]
        ],
        thresholds_by_workstream_id: Mapping[str | None, RiskThresholds],
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
        *,
        task_keys: set[str],
    ) -> list[RiskFinding]:
        if not repo_scope:
            return []
        facts = await self._time_series_repository.list_recent_facts(
            tenant_id, sources=("vcs_pull_request",), limit=_RISK_FACT_SCAN_LIMIT
        )
        latest_by_pr: dict[tuple[str, str], FactEvent] = {}
        for fact in sorted(facts, key=lambda item: (item.observed_at, item.ingested_at)):
            repo = _payload_str(fact.payload, "repo")
            pr_id = _payload_str(fact.payload, "id")
            if repo is None or pr_id is None or repo not in repo_scope:
                continue
            latest_by_pr[(repo, pr_id)] = fact

        findings: list[RiskFinding] = []
        for (repo, pr_id), fact in latest_by_pr.items():
            # Closed without merging is no longer waiting on anyone. Facts from
            # before the state was recorded have none and count as open.
            if _payload_bool(fact.payload, "merged") or fact.payload.get("state") == "closed":
                continue
            opened_at = _payload_datetime(fact.payload, "opened_at") or fact.observed_at
            age_days = _age_days(opened_at, as_of)
            if age_days is None:
                continue
            work_item, workstream = workstream_by_repo_and_pr.get((repo, pr_id), (None, None))
            thresholds = thresholds_by_workstream_id.get(
                workstream.id if workstream is not None else None,
                thresholds_by_workstream_id[None],
            )
            if age_days < thresholds.pr_age_days:
                continue
            # A pull request whose author is not a linked member is recorded on
            # the repo; the repo is no one's owner.
            author_id = fact.entity_ref.id if fact.entity_ref.kind is NodeKind.DEVELOPER else None
            owner_id = (
                _string_metadata(work_item, "owner_id") if work_item is not None else None
            ) or author_id
            title = _payload_str(fact.payload, "title") or f"PR {pr_id}"
            entity_ref = work_item.ref if work_item is not None else fact.entity_ref
            findings.append(
                await self._build_finding(
                    tenant_id=tenant_id,
                    rule_id=RiskRuleId.PR_AGE,
                    threshold_days=thresholds.pr_age_days,
                    entity_ref=entity_ref,
                    issue_ids=_request_issue_ids(entity_ref, fact, task_keys),
                    workstream_id=workstream.id if workstream is not None else None,
                    reason=(
                        f"Pull request '{title}' in {repo} has been open for {_days(age_days)}."
                    ),
                    evidence=pull_request_evidence(
                        repo=repo,
                        pr_id=pr_id,
                        github_base_url=self._provider_config.github_base_url,
                        metadata=work_item.metadata if work_item is not None else None,
                        provider_url=_payload_str(fact.payload, "web_url"),
                    ),
                    age_days=age_days,
                    owner_id=owner_id,
                    as_of=as_of,
                    owner_cache=owner_cache,
                    blocker_cache=blocker_cache,
                )
            )
        return findings

    async def _build_finding(
        self,
        *,
        tenant_id: str,
        rule_id: RiskRuleId,
        threshold_days: int,
        entity_ref: EntityRef,
        issue_ids: frozenset[str],
        workstream_id: str | None,
        reason: str,
        evidence: RiskEvidence,
        age_days: int,
        owner_id: str | None,
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
    ) -> RiskFinding:
        """``issue_ids``: the work the finding is about, which a blocker must be on to vouch."""
        owner_status = await self._owner_status(tenant_id, owner_id, as_of, owner_cache)
        has_relevant_blockers = await self._owner_has_relevant_blockers(
            tenant_id, owner_id, issue_ids, as_of, blocker_cache
        )
        return RiskFinding(
            tenant_id=tenant_id,
            rule_id=rule_id,
            severity=_severity_for_age(age_days, threshold_days),
            entity_ref=entity_ref,
            workstream_id=workstream_id,
            reason=reason,
            evidence=evidence,
            age_days=age_days,
            threshold_days=threshold_days,
            detected_at=datetime.now(tz=UTC),
            status=RiskFindingStatus.OPEN,
            owner_id=owner_id,
            owner_status_summary=owner_status.summary if owner_status is not None else None,
            owner_status_source=owner_status.source if owner_status is not None else None,
            owner_status_as_of=owner_status.as_of if owner_status is not None else None,
            owner_status_has_blockers=has_relevant_blockers,
        )

    async def _owner_status(
        self,
        tenant_id: str,
        owner_id: str | None,
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
    ) -> DeveloperStatus | None:
        if owner_id is None:
            return None
        if owner_id not in owner_cache:
            owner_cache[owner_id] = await self._status_repository.latest_developer_status(
                tenant_id, owner_id, as_of
            )
        return owner_cache[owner_id]

    async def _owner_open_blockers(
        self,
        tenant_id: str,
        owner_id: str,
        as_of: date,
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
    ) -> tuple[ResolvedBlocker, ...]:
        if owner_id not in blocker_cache:
            blocker_cache[owner_id] = await self._blocker_resolution.open_blockers_for_developer(
                tenant_id, owner_id, as_of
            )
        return blocker_cache[owner_id]

    async def _owner_has_relevant_blockers(
        self,
        tenant_id: str,
        owner_id: str | None,
        issue_ids: frozenset[str],
        as_of: date,
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
    ) -> bool:
        """True iff an open blocker of the owner can explain THIS work.

        ``issue_ids`` are the work items and issues the finding is about: its
        own work item, and for a pull request the issues it names
        (``_request_issue_ids``), never the person it is filed on. Relevant
        means unattributed (it could be about anything, so the owner keeps the
        benefit of the doubt) or attributed to one of them. A blocker
        attributed to different work no longer vouches for this one.
        """
        if owner_id is None:
            return False
        blockers = await self._owner_open_blockers(tenant_id, owner_id, as_of, blocker_cache)
        return any(
            blocker.unattributed
            or (blocker.work_item_ref is not None and blocker.work_item_ref.id in issue_ids)
            for blocker in blockers
        )

    def _default_thresholds(self) -> RiskThresholds:
        return RiskThresholds(
            feature_no_pr_days=self._provider_config.default_no_pr_days,
            pr_age_days=self._provider_config.default_pr_age_days,
            stale_days=self._provider_config.default_stale_days,
        )

    async def _cached_thresholds(
        self,
        tenant_id: str,
        workstream_id: str | None,
        cache: dict[str | None, RiskThresholds],
    ) -> RiskThresholds:
        if workstream_id not in cache:
            workstream = (
                await self._graph_repository.get_node(tenant_id, workstream_id)
                if workstream_id is not None
                else None
            )
            cache[workstream_id] = self._thresholds_for_workstream(workstream)
        return cache[workstream_id]

    def _thresholds_for_workstream(self, workstream: GraphNode | None) -> RiskThresholds:
        if workstream is None:
            return self._default_thresholds()
        metadata = workstream.metadata
        return RiskThresholds(
            feature_no_pr_days=_int_metadata(metadata, "risk_no_pr_days")
            or self._provider_config.default_no_pr_days,
            pr_age_days=_int_metadata(metadata, "risk_pr_age_days")
            or self._provider_config.default_pr_age_days,
            stale_days=_int_metadata(metadata, "risk_stale_days")
            or self._provider_config.default_stale_days,
        )

    def _project_repo_scope(
        self,
        project_id: str,
        nodes_by_id: Mapping[str, GraphNode],
        edges: Sequence[GraphEdge],
    ) -> set[str]:
        project = nodes_by_id.get(project_id)
        repos = set(_parse_repo_list(project.metadata.get("github_repos"))) if project else set()
        for edge in edges:
            if edge.from_node_id != project_id:
                continue
            pod = nodes_by_id.get(edge.to_node_id)
            if pod is not None and pod.kind is NodeKind.POD:
                repos.update(_parse_repo_list(pod.metadata.get("github_repos")))
        return repos

    # ---- drift detection (stated status vs hard signals) ----------------

    async def _detect_project_drift(
        self,
        tenant_id: str,
        project_id: str,
        as_of: date,
        *,
        green_over_red: bool = True,
    ) -> list[DriftFinding]:
        """The project's drift findings; ``green_over_red=False`` leaves that structural one out.

        ``green_over_red`` is read from the stored rollup, so the rollup's own
        read of drift (``owner_drift``) skips it rather than read its last run.
        """
        nodes = await self._graph_repository.list_nodes(tenant_id, as_of=as_of)
        nodes_by_id = {node.id: node for node in nodes}
        edges = [
            edge
            for edge in await self._graph_repository.list_edges(tenant_id, kind=EdgeKind.CONTAINS)
            if edge.is_active_on(as_of)
        ]
        workstream_ids = [
            edge.to_node_id
            for edge in edges
            if edge.from_node_id == project_id
            and nodes_by_id.get(edge.to_node_id) is not None
            and nodes_by_id[edge.to_node_id].kind is NodeKind.WORKSTREAM
        ]
        repo_scope = self._project_repo_scope(project_id, nodes_by_id, edges)
        activity_by_repo = await self._repo_activity(tenant_id, repo_scope)
        rag_by_entity = await self._node_status_rag(tenant_id, as_of) if green_over_red else {}
        owner_cache: dict[str, DeveloperStatus | None] = {}
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]] = {}
        findings: list[DriftFinding] = []
        for workstream_id in workstream_ids:
            workstream = nodes_by_id.get(workstream_id)
            work_items = [
                nodes_by_id[edge.to_node_id]
                for edge in edges
                if edge.from_node_id == workstream_id
                and nodes_by_id.get(edge.to_node_id) is not None
                and nodes_by_id[edge.to_node_id].kind is NodeKind.WORK_ITEM
            ]
            red_child: GraphNode | None = None
            for item in work_items:
                item_findings, item_is_red = await self._work_item_drift(
                    tenant_id,
                    workstream_id,
                    item,
                    activity_by_repo,
                    rag_by_entity,
                    as_of,
                    owner_cache,
                    blocker_cache,
                )
                findings.extend(item_findings)
                if item_is_red and red_child is None:
                    red_child = item
            if (
                green_over_red
                and workstream is not None
                and rag_by_entity.get(workstream.id) is Rag.GREEN
                and red_child is not None
            ):
                findings.append(
                    self._drift_finding(
                        tenant_id=tenant_id,
                        kind=DriftFindingKind.GREEN_OVER_RED,
                        severity=Rag.RED,
                        entity_ref=workstream.ref,
                        workstream_id=workstream.id,
                        reason=(
                            f"{workstream.name} rolls up green while critical-path child "
                            f"'{red_child.name}' is red."
                        ),
                        owner_id=_string_metadata(red_child, "owner_id"),
                        stated_source=None,
                        evidence=RiskEvidence(identifier=red_child.id),
                        child_entity_ref=red_child.ref,
                    )
                )
        findings.extend(
            await self._merged_issue_open_drift(
                tenant_id, project_id, nodes_by_id, edges, repo_scope, as_of
            )
        )
        findings.extend(
            await self._failing_build_drift(
                tenant_id, project_id, nodes_by_id, edges, repo_scope, as_of
            )
        )
        findings.extend(await self._checkin_drift(tenant_id, project_id, nodes_by_id, edges, as_of))
        return findings

    async def _checkin_drift(
        self,
        tenant_id: str,
        project_id: str,
        nodes_by_id: Mapping[str, GraphNode],
        contains_edges: Sequence[GraphEdge],
        as_of: date,
    ) -> list[DriftFinding]:
        """What check-ins of ``as_of`` said about the project's issues that the facts contradict.

        Recorded by the status collector when a check-in is finalized (see
        ``core/application/checkin_drift.py``). Structural like
        ``merged_issue_open``: nobody's status is downgraded for it. The owner
        is the issue's assignee, else the person who said it. ETAs are compared
        only between people who own or work the issue (N43): its assignee and
        anyone whose branch, commit or merge request names it. Anyone else's ETA,
        a coordinator's or a manager's, is no disagreement.
        """
        tasks = _project_tasks(project_id, nodes_by_id, contains_edges)
        if not tasks:
            return []
        since = datetime.combine(as_of - timedelta(days=1), time.min, tzinfo=UTC)
        facts = await self._time_series_repository.list_recent_facts(
            tenant_id,
            since=since,
            sources=(CHECKIN_DRIFT_FACT_SOURCE,),
            limit=_RISK_FACT_SCAN_LIMIT,
        )
        if not facts:
            return []
        merge_requests = await self._time_series_repository.list_recent_facts(
            tenant_id, sources=(MERGE_REQUEST_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
        )
        assignees = {
            edge.to_node_id: edge.from_node_id
            for edge in await self._graph_repository.list_edges(
                tenant_id, kind=EdgeKind.ASSIGNED_TO
            )
            if edge.to_node_id in tasks and edge.is_active_on(as_of)
        }
        commits: list[FactEvent] = []
        if any(fact.payload.get("kind") in (SAID_IN_REVIEW_NO_MR, ETA_STATED) for fact in facts):
            commits = await self._time_series_repository.list_recent_facts(
                tenant_id, sources=(COMMIT_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
            )
        project_keys = frozenset(tasks)

        def roles_of(developer_id: str) -> frozenset[str]:
            speaker = nodes_by_id.get(developer_id)
            return member_roles(speaker.metadata if speaker is not None else None)

        def is_code_work(issue_key: str, developer_id: str) -> bool:
            # N26: a review that is not code work (Mina's, a PO's, on CHK-10) is
            # no drift, also when it was recorded before that rule.
            return bool(
                code_work_keys(
                    [issue_key],
                    developer_id=developer_id,
                    roles=roles_of(developer_id),
                    merge_request_facts=merge_requests,
                    commit_facts=commits,
                    project_task_keys=lambda _key: project_keys,
                )
            )

        return [
            self._drift_finding(
                tenant_id=tenant_id,
                kind=DriftFindingKind(signal.kind),
                severity=Rag.AMBER,
                entity_ref=tasks[signal.issue_key].ref,
                workstream_id=None,
                reason=signal.reason,
                owner_id=assignees.get(signal.issue_key) or signal.stated_by or None,
                stated_source=signal.stated_source,
                evidence=RiskEvidence(identifier=signal.issue_key),
            )
            for signal in checkin_drift_signals(
                facts,
                issue_keys=set(tasks),
                as_of=as_of,
                merge_request_facts=merge_requests,
                owners=assignees,
                is_code_work=is_code_work,
                workers=issue_workers(set(tasks), merge_requests, commits),
                names=member_names(nodes_by_id.values()),
            )
        ]

    async def _merged_issue_open_drift(
        self,
        tenant_id: str,
        project_id: str,
        nodes_by_id: Mapping[str, GraphNode],
        contains_edges: Sequence[GraphEdge],
        repo_scope: set[str],
        as_of: date,
    ) -> list[DriftFinding]:
        """Issues the tracker still shows open although their merge request was merged.

        The merge request is matched to the issue by the key in its source
        branch or title. An issue that still has another request open is work
        in progress, not drift. Structural like ``green_over_red``: nobody's
        status is downgraded for it.
        """
        tasks = _project_tasks(project_id, nodes_by_id, contains_edges)
        if not tasks or not repo_scope:
            return []
        requests_by_key = await self._merge_requests_by_issue_key(tenant_id, repo_scope, set(tasks))
        assignees = {
            edge.to_node_id: edge.from_node_id
            for edge in await self._graph_repository.list_edges(
                tenant_id, kind=EdgeKind.ASSIGNED_TO
            )
            if edge.to_node_id in tasks and edge.is_active_on(as_of)
        }
        findings: list[DriftFinding] = []
        for key, requests in sorted(requests_by_key.items()):
            task = tasks[key]
            if (_string_metadata(task, "state") or "").lower() == "done":
                continue
            merged = [fact for fact in requests if _payload_bool(fact.payload, "merged")]
            still_open = [
                fact
                for fact in requests
                if not _payload_bool(fact.payload, "merged")
                and fact.payload.get("state") != "closed"
            ]
            if not merged or still_open:
                continue
            latest = max(merged, key=lambda fact: fact.observed_at)
            days = _age_days(latest.observed_at, as_of) or 0
            if days < _MERGED_ISSUE_GRACE_DAYS:
                continue
            repo = _payload_str(latest.payload, "repo") or "repo"
            pr_id = _payload_str(latest.payload, "id") or "?"
            title = _payload_str(latest.payload, "title") or f"merge request {pr_id}"
            status = _string_metadata(task, "status") or _string_metadata(task, "state") or "open"
            findings.append(
                self._drift_finding(
                    tenant_id=tenant_id,
                    kind=DriftFindingKind.MERGED_ISSUE_OPEN,
                    severity=Rag.AMBER,
                    entity_ref=task.ref,
                    workstream_id=None,
                    reason=(
                        f"'{title}' in {repo} was merged {_days(days)} ago, but {key} is "
                        f"still '{status}' in the issue tracker."
                    ),
                    owner_id=assignees.get(key),
                    stated_source=None,
                    evidence=RiskEvidence(
                        identifier=f"{repo}#{pr_id}",
                        url=_payload_str(latest.payload, "web_url"),
                    ),
                )
            )
        return findings

    async def _failing_build_drift(
        self,
        tenant_id: str,
        project_id: str,
        nodes_by_id: Mapping[str, GraphNode],
        contains_edges: Sequence[GraphEdge],
        repo_scope: set[str],
        as_of: date,
    ) -> list[DriftFinding]:
        """Issues the tracker shows done although their code fails to build.

        Merged, the build is the target branch's after the merge; still open,
        the request's own. Structural like ``merged_issue_open``: nobody's
        status is downgraded for it.
        """
        done = {
            key: task
            for key, task in _project_tasks(project_id, nodes_by_id, contains_edges).items()
            if (_string_metadata(task, "state") or "").lower() == "done"
        }
        if not done or not repo_scope:
            return []
        failing = failing_builds(
            await self._time_series_repository.list_recent_facts(
                tenant_id, sources=(BUILD_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
            )
        )
        if not failing:
            return []
        requests_by_key = await self._merge_requests_by_issue_key(tenant_id, repo_scope, set(done))
        assignees = {
            edge.to_node_id: edge.from_node_id
            for edge in await self._graph_repository.list_edges(
                tenant_id, kind=EdgeKind.ASSIGNED_TO
            )
            if edge.to_node_id in done and edge.is_active_on(as_of)
        }
        findings: list[DriftFinding] = []
        for key, requests in sorted(requests_by_key.items()):
            for request in sorted(requests, key=lambda fact: fact.observed_at, reverse=True):
                repo = _payload_str(request.payload, "repo") or "repo"
                build = failing.get((repo, _payload_str(request.payload, "build_sha") or ""))
                if build is None:
                    continue
                branch = _payload_str(build.payload, "merged_into")
                findings.append(
                    self._drift_finding(
                        tenant_id=tenant_id,
                        kind=DriftFindingKind.DONE_WITH_FAILING_BUILD,
                        severity=Rag.AMBER,
                        entity_ref=done[key].ref,
                        workstream_id=None,
                        reason=(
                            f"{key} is done, but the build on {branch} failed after its merge."
                            if branch
                            else f"{key} is done, but its open merge request fails to build."
                        ),
                        owner_id=assignees.get(key),
                        stated_source=None,
                        evidence=RiskEvidence(
                            identifier=f"{repo}#{_payload_str(request.payload, 'id') or '?'}",
                            url=_payload_str(build.payload, "web_url")
                            or _payload_str(request.payload, "web_url"),
                        ),
                    )
                )
                break
        return findings

    async def _merge_requests_by_issue_key(
        self, tenant_id: str, repo_scope: set[str], issue_keys: set[str]
    ) -> dict[str, list[FactEvent]]:
        """The latest fact of each in-scope merge request, grouped by the issue key it names."""
        facts = await self._time_series_repository.list_recent_facts(
            tenant_id, sources=(MERGE_REQUEST_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
        )
        return merge_requests_by_issue_key(facts, issue_keys, repo_scope=repo_scope)

    async def _work_item_drift(
        self,
        tenant_id: str,
        workstream_id: str,
        item: GraphNode,
        activity_by_repo: Mapping[str, datetime],
        rag_by_entity: Mapping[str, Rag],
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
    ) -> tuple[list[DriftFinding], bool]:
        findings: list[DriftFinding] = []
        state = (_string_metadata(item, "state") or "proposed").lower()
        pr_id = _string_metadata(item, "pr_id")
        owner_id = _string_metadata(item, "owner_id")
        repo = _string_metadata(item, "repo")
        owner_status = await self._owner_status(tenant_id, owner_id, as_of, owner_cache)
        reference_at = _datetime_metadata(item, "last_transition_at") or _datetime_metadata(
            item, "created_at"
        )
        age_days = _age_days(reference_at, as_of) or 0
        no_activity_days = self._provider_config.default_no_activity_days

        if state in self._provider_config.done_states and not pr_id:
            findings.append(
                self._drift_finding(
                    tenant_id=tenant_id,
                    kind=DriftFindingKind.SAID_DONE_NO_PR,
                    severity=Rag.RED,
                    entity_ref=item.ref,
                    workstream_id=workstream_id,
                    reason=f"{item.name} is marked '{state}' but has no linked pull request.",
                    owner_id=owner_id,
                    stated_source=owner_status.source if owner_status is not None else None,
                    evidence=RiskEvidence(identifier=item.id),
                )
            )

        if (
            state == "in_progress"
            and not pr_id
            and owner_status is not None
            and owner_status.source in _GREEN_STATUS_SOURCES
            and not await self._owner_has_relevant_blockers(
                tenant_id, owner_id, frozenset({item.id}), as_of, blocker_cache
            )
            and not self._has_recent_activity(repo, activity_by_repo, as_of)
            and age_days >= no_activity_days
        ):
            findings.append(
                self._drift_finding(
                    tenant_id=tenant_id,
                    kind=DriftFindingKind.CLAIMED_PROGRESS_NO_ACTIVITY,
                    severity=Rag.AMBER,
                    entity_ref=item.ref,
                    workstream_id=workstream_id,
                    reason=(
                        f"{item.name} owner reported progress but there has been no Git/PR "
                        f"activity in {_days(age_days)}."
                    ),
                    owner_id=owner_id,
                    stated_source=owner_status.source,
                    evidence=RiskEvidence(identifier=item.id),
                )
            )

        item_is_red = state == "blocked" or rag_by_entity.get(item.id) is Rag.RED
        return findings, item_is_red

    def _has_recent_activity(
        self,
        repo: str | None,
        activity_by_repo: Mapping[str, datetime],
        as_of: date,
    ) -> bool:
        if repo is None:
            return False
        latest = activity_by_repo.get(repo)
        if latest is None:
            return False
        return (as_of - latest.date()).days < self._provider_config.default_no_activity_days

    async def _repo_activity(self, tenant_id: str, repo_scope: set[str]) -> dict[str, datetime]:
        if not repo_scope:
            return {}
        facts = await self._time_series_repository.list_recent_facts(
            tenant_id, sources=_VCS_FACT_SOURCES, limit=_RISK_FACT_SCAN_LIMIT
        )
        latest: dict[str, datetime] = {}
        for fact in facts:
            repo = _payload_str(fact.payload, "repo")
            if repo is None or repo not in repo_scope:
                continue
            observed = _payload_datetime(fact.payload, "opened_at") or fact.observed_at
            current = latest.get(repo)
            if current is None or observed > current:
                latest[repo] = observed
        return latest

    async def _node_status_rag(self, tenant_id: str, as_of: date) -> dict[str, Rag]:
        if self._rollup_repository is None:
            return {}
        statuses: list[NodeStatus] = await self._rollup_repository.list_node_statuses(
            tenant_id, as_of
        )
        return {status.entity_ref.id: status.rag for status in statuses}

    def _drift_finding(
        self,
        *,
        tenant_id: str,
        kind: DriftFindingKind,
        severity: Rag,
        entity_ref: EntityRef,
        workstream_id: str | None,
        reason: str,
        owner_id: str | None,
        stated_source: StatusSource | None,
        evidence: RiskEvidence | None,
        child_entity_ref: EntityRef | None = None,
    ) -> DriftFinding:
        return DriftFinding(
            tenant_id=tenant_id,
            kind=kind,
            severity=severity,
            entity_ref=entity_ref,
            workstream_id=workstream_id,
            reason=reason,
            detected_at=datetime.now(tz=UTC),
            owner_id=owner_id,
            stated_source=stated_source,
            evidence=evidence,
            child_entity_ref=child_entity_ref,
        )

    async def _append_drift_fact(self, finding: DriftFinding, project_id: str, as_of: date) -> None:
        payload: dict[str, JsonScalar] = {
            "project_id": project_id,
            "as_of": as_of.isoformat(),
            "kind": finding.kind.value,
            "severity": finding.severity.value,
            "reason": finding.reason,
            "owner_id": finding.owner_id,
            "workstream_id": finding.workstream_id,
            "entity_kind": finding.entity_ref.kind.value,
            "entity_id": finding.entity_ref.id,
            "stated_source": finding.stated_source.value if finding.stated_source else None,
            "child_entity_id": (
                finding.child_entity_ref.id if finding.child_entity_ref is not None else None
            ),
            "detected_at": finding.detected_at.isoformat(),
        }
        await self._time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=finding.tenant_id,
                source=DRIFT_FACT_SOURCE,
                entity_ref=finding.entity_ref,
                payload=payload,
                observed_at=finding.detected_at,
                correlation_id=_drift_key(finding, project_id, as_of),
            )
        )

    async def _record_drift_seen(
        self,
        tenant_id: str,
        project_id: str,
        findings: Sequence[DriftFinding],
        as_of: date,
    ) -> None:
        """Record each finding the scan sees open for the first time, and each it no
        longer sees: one ``drift_seen`` fact per change, never one per scan.

        A finding open since an earlier scan keeps the day it was first seen, so its
        age counts from then; one that cleared and came back is first seen again.
        """
        seen = await self._drift_seen(tenant_id, as_of)
        open_now = seen.open_in(project_id)
        current = {_drift_seen_key(finding, project_id): finding for finding in findings}
        for key, finding in current.items():
            if key not in open_now:
                await self._append_drift_seen(tenant_id, key, project_id, finding, as_of)
        for key, fact in open_now.items():
            if key in current:
                continue
            await self._time_series_repository.append_fact_once(
                FactEvent(
                    tenant_id=tenant_id,
                    source=DRIFT_SEEN_FACT_SOURCE,
                    entity_ref=fact.entity_ref,
                    payload={**fact.payload, "transition": "cleared"},
                    observed_at=datetime.now(tz=UTC),
                    correlation_id=f"drift-seen:{key}:cleared:{as_of.isoformat()}",
                )
            )

    async def _append_drift_seen(
        self, tenant_id: str, key: str, project_id: str, finding: DriftFinding, as_of: date
    ) -> None:
        await self._time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=tenant_id,
                source=DRIFT_SEEN_FACT_SOURCE,
                entity_ref=finding.entity_ref,
                payload={
                    "key": key,
                    "project_id": project_id,
                    "kind": finding.kind.value,
                    "entity_kind": finding.entity_ref.kind.value,
                    "entity_id": finding.entity_ref.id,
                    "first_seen_at": finding.detected_at.isoformat(),
                    "transition": "opened",
                },
                observed_at=finding.detected_at,
                correlation_id=f"drift-seen:{key}:opened:{as_of.isoformat()}",
            )
        )

    async def _enrich_contradicted_confidence(
        self,
        tenant_id: str,
        findings: Sequence[DriftFinding],
        as_of: date,
    ) -> int:
        """Downgrade a stated status that hard signals contradict.

        A ``said_done_no_pr`` / ``claimed_progress_no_activity`` finding means
        the developer's own status is contradicted by hard signals, so a status
        presented as green (confirmed/inferred) must not stay green: it is
        recorded as ``partial`` (unconfirmed). The downgrade is deliberately
        person-global: a status is one person-level claim, so one contradicted
        item taints the whole claim. It is skipped when every contradicted
        work item already carries an open blocker attributed to it -- the
        developer disclosed the problem, so the claim was honest.
        ``green_over_red`` is structural, not a personal-claim contradiction,
        so it never downgrades a person.
        """
        contradiction_kinds = {
            DriftFindingKind.SAID_DONE_NO_PR,
            DriftFindingKind.CLAIMED_PROGRESS_NO_ACTIVITY,
        }
        contradicted_items_by_owner: dict[str, set[str]] = {}
        for finding in findings:
            if finding.owner_id is not None and finding.kind in contradiction_kinds:
                contradicted_items_by_owner.setdefault(finding.owner_id, set()).add(
                    finding.entity_ref.id
                )
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]] = {}
        downgraded = 0
        for owner_id, item_ids in sorted(contradicted_items_by_owner.items()):
            status = await self._status_repository.latest_developer_status(
                tenant_id, owner_id, as_of
            )
            if status is None or status.source not in _GREEN_STATUS_SOURCES:
                continue
            blockers = await self._owner_open_blockers(tenant_id, owner_id, as_of, blocker_cache)
            disclosed_items = {
                blocker.work_item_ref.id
                for blocker in blockers
                if blocker.work_item_ref is not None
            }
            if item_ids <= disclosed_items:
                continue
            await self._status_repository.record_developer_status(
                replace(status, source=StatusSource.PARTIAL, developer_confirmed=False)
            )
            downgraded += 1
        return downgraded

    # ---- persisted risk facts (open/cleared deltas) ----------------------

    async def _persist_delta(
        self,
        tenant_id: str,
        project_id: str,
        previous: list[RiskFinding],
        current: list[RiskFinding],
        as_of: date,
    ) -> RiskAssessmentDelta:
        previous_by_key = {_risk_key(finding): finding for finding in previous}
        current_by_key = {_risk_key(finding): finding for finding in current}

        newly_opened = [
            finding for key, finding in current_by_key.items() if key not in previous_by_key
        ]
        newly_cleared = [
            replace(previous_by_key[key], status=RiskFindingStatus.CLEARED)
            for key in previous_by_key
            if key not in current_by_key
        ]

        for finding in newly_opened:
            await self._append_risk_fact(tenant_id, project_id, finding, as_of, transition="opened")
        for finding in newly_cleared:
            await self._append_risk_fact(
                tenant_id, project_id, finding, as_of, transition="cleared"
            )

        return RiskAssessmentDelta(
            project_id=project_id,
            as_of=as_of,
            open_findings=tuple(current),
            newly_opened=tuple(newly_opened),
            newly_cleared=tuple(newly_cleared),
        )

    async def _append_risk_fact(
        self,
        tenant_id: str,
        project_id: str,
        finding: RiskFinding,
        as_of: date,
        *,
        transition: str,
    ) -> None:
        risk_key = _risk_key(finding)
        # Owned findings target the developer entity ref so the existing,
        # already-polled daily check-in context (StatusCollector.build_context)
        # naturally surfaces this risk next time that developer is asked for
        # status -- no new dispatch path or event-driven trigger is added.
        entity_ref = (
            replace(finding.entity_ref, kind=NodeKind.DEVELOPER, id=finding.owner_id)
            if finding.owner_id is not None
            else finding.entity_ref
        )
        payload: dict[str, JsonScalar] = {
            "risk_key": risk_key,
            "rule_id": finding.rule_id.value,
            "severity": finding.severity.value,
            "entity_kind": finding.entity_ref.kind.value,
            "entity_id": finding.entity_ref.id,
            "workstream_id": finding.workstream_id,
            "project_id": project_id,
            "reason": finding.reason,
            "evidence_identifier": finding.evidence.identifier,
            "evidence_url": finding.evidence.url,
            "evidence_url_is_user_supplied": finding.evidence.url_is_user_supplied,
            "age_days": finding.age_days,
            "threshold_days": finding.threshold_days,
            "owner_id": finding.owner_id,
            "detected_at": finding.detected_at.isoformat(),
            "transition": transition,
        }
        await self._time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=tenant_id,
                source=RISK_FACT_SOURCE,
                entity_ref=entity_ref,
                payload=payload,
                observed_at=datetime.now(tz=UTC),
                correlation_id=f"risk:{tenant_id}:{risk_key}:{transition}:{as_of.isoformat()}",
            )
        )

    async def _load_open_findings(
        self,
        tenant_id: str,
        *,
        project_id: str | None,
        as_of: date,
        requests: _MergeRequests | None = None,
        facts: Sequence[FactEvent] | None = None,
    ) -> list[RiskFinding]:
        requests = requests or self._merge_requests(tenant_id, as_of)
        if facts is None:
            facts = await self._time_series_repository.list_recent_facts(
                tenant_id, sources=(RISK_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
            )
        if project_id is not None:
            facts = [
                fact for fact in facts if _payload_str(fact.payload, "project_id") == project_id
            ]
        latest_by_key: dict[str, FactEvent] = {}
        for fact in sorted(facts, key=lambda item: (item.observed_at, item.ingested_at)):
            key = _fact_risk_key(fact.payload)
            if key is None:
                continue
            latest_by_key[key] = fact

        owner_cache: dict[str, DeveloperStatus | None] = {}
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]] = {}
        threshold_cache: dict[str | None, RiskThresholds] = {}
        findings: list[RiskFinding] = []
        for fact in latest_by_key.values():
            if _payload_str(fact.payload, "transition") != "opened":
                continue
            finding = await self._finding_from_fact(
                tenant_id, fact, as_of, owner_cache, blocker_cache, threshold_cache, requests
            )
            if finding is not None:
                findings.append(finding)
        return sorted(
            findings,
            key=lambda finding: (_SEVERITY_RANK[finding.severity], finding.age_days),
        )

    async def _finding_from_fact(
        self,
        tenant_id: str,
        fact: FactEvent,
        as_of: date,
        owner_cache: dict[str, DeveloperStatus | None],
        blocker_cache: dict[str, tuple[ResolvedBlocker, ...]],
        threshold_cache: dict[str | None, RiskThresholds],
        requests: _MergeRequests,
    ) -> RiskFinding | None:
        rule_id_value = _payload_str(fact.payload, "rule_id")
        entity_kind_value = _payload_str(fact.payload, "entity_kind")
        entity_id = _payload_str(fact.payload, "entity_id")
        reason = _payload_str(fact.payload, "reason")
        identifier = _payload_str(fact.payload, "evidence_identifier")
        detected_at_value = _payload_str(fact.payload, "detected_at")
        if not (rule_id_value and entity_kind_value and entity_id and reason and identifier):
            return None
        try:
            rule_id = RiskRuleId(rule_id_value)
            entity_kind = NodeKind(entity_kind_value)
        except ValueError:
            return None
        detected_at = _optional_datetime(detected_at_value) or fact.observed_at
        owner_id = _payload_str(fact.payload, "owner_id")
        owner_status = await self._owner_status(tenant_id, owner_id, as_of, owner_cache)
        entity_ref = EntityRef(tenant_id=tenant_id, kind=entity_kind, id=entity_id)
        # Only an owner's blocker can vouch, so the work is looked up only for one.
        issue_ids = (
            await requests.issue_ids(rule_id, entity_ref, identifier)
            if owner_id is not None
            else frozenset()
        )
        has_relevant_blockers = await self._owner_has_relevant_blockers(
            tenant_id, owner_id, issue_ids, as_of, blocker_cache
        )
        current_age_days = max(0, (as_of - detected_at.date()).days) + (
            _payload_int(fact.payload, "age_days") or 0
        )
        # An open finding keeps ageing, so judge it against the age it has now
        # rather than the age it had when the rule first fired — otherwise a
        # card can read "open 21d" while still showing the amber it was born
        # with. A finding is only re-recorded when it opens, so a fact written
        # before the threshold was persisted would otherwise stay frozen for
        # its whole life; resolve the rule's threshold from config for those.
        # The sentence counts days too, so it is worded again with the same age:
        # the recorded one says what was true when the finding opened (the feed
        # keeps it), and beside today's age it read as a second, older age.
        workstream_id = _payload_str(fact.payload, "workstream_id")
        threshold_days = _payload_int(fact.payload, "threshold_days")
        if threshold_days is None:
            thresholds = await self._cached_thresholds(tenant_id, workstream_id, threshold_cache)
            threshold_days = _threshold_for_rule(thresholds, rule_id)
        severity = _severity_for_age(current_age_days, threshold_days)
        return RiskFinding(
            tenant_id=tenant_id,
            rule_id=rule_id,
            severity=severity,
            entity_ref=entity_ref,
            workstream_id=workstream_id,
            reason=_reason_at_age(rule_id, reason, current_age_days),
            evidence=RiskEvidence(
                identifier=identifier,
                url=_payload_str(fact.payload, "evidence_url"),
                url_is_user_supplied=bool(
                    _payload_bool(fact.payload, "evidence_url_is_user_supplied")
                ),
            ),
            age_days=current_age_days,
            threshold_days=threshold_days,
            detected_at=detected_at,
            status=RiskFindingStatus.OPEN,
            owner_id=owner_id,
            owner_status_summary=owner_status.summary if owner_status is not None else None,
            owner_status_source=owner_status.source if owner_status is not None else None,
            owner_status_as_of=owner_status.as_of if owner_status is not None else None,
            owner_status_has_blockers=has_relevant_blockers,
        )

    async def _ensure_project(self, tenant_id: str, project_id: str, as_of: date) -> GraphNode:
        node = await self._graph_repository.get_node(tenant_id, project_id, as_of=as_of)
        if node is None:
            raise GraphNotFound(f"project {project_id} not found for tenant {tenant_id}")
        if node.kind is not NodeKind.PROJECT:
            raise GraphNotFound(f"{project_id} exists as a {node.kind.value}, not a project")
        return node


_SEVERITY_RANK: dict[Rag, int] = {Rag.RED: 0, Rag.AMBER: 1, Rag.UNKNOWN: 2, Rag.GREEN: 3}


def _risk_key(finding: RiskFinding) -> str:
    """What makes a finding the same one on the next assessment, and in the portfolio read."""
    return _compose_risk_key(
        finding.rule_id.value,
        finding.entity_ref.kind.value,
        finding.entity_ref.id,
        finding.evidence.identifier,
    )


def _fact_risk_key(payload: Mapping[str, JsonScalar]) -> str | None:
    """The key of the finding a risk fact records; None for a fact that carries none.

    Worked out from the fact's fields, not its stored ``risk_key``: a fact recorded
    before the request was part of a pull request's key carries one key for all of
    its author's requests.
    """
    stored = _payload_str(payload, "risk_key")
    if stored is None:
        return None
    rule_id = _payload_str(payload, "rule_id")
    entity_kind = _payload_str(payload, "entity_kind")
    entity_id = _payload_str(payload, "entity_id")
    evidence = _payload_str(payload, "evidence_identifier")
    if rule_id and entity_kind and entity_id and evidence:
        return _compose_risk_key(rule_id, entity_kind, entity_id, evidence)
    return stored


def _compose_risk_key(rule_id: str, entity_kind: str, entity_id: str, evidence: str) -> str:
    """One finding per rule and entity; for a pull request, one per request.

    A request no work item claims is filed on its author (or its repository), who
    can have several open at once. Keyed by the author alone they were one finding:
    the second was never recorded, and the portfolio read kept the latest of them
    across projects.
    """
    key = f"{rule_id}:{entity_kind}:{entity_id}"
    return f"{key}:{evidence}" if rule_id == RiskRuleId.PR_AGE.value else key


def _pull_request_ref(finding: RiskFinding) -> tuple[str, str]:
    """The ``(repo, id)`` a ``pr_age`` finding is about, from its ``repo#id`` evidence."""
    return _pull_request_ref_of(finding.evidence.identifier)


def _pull_request_ref_of(identifier: str) -> tuple[str, str]:
    repo, _, pr_id = identifier.rpartition("#")
    return repo, pr_id


#: The kinds of node a finding can be about that a blocker can be raised on.
_WORK_KINDS = frozenset({NodeKind.WORK_ITEM, NodeKind.TASK})


def _own_issue_ids(entity_ref: EntityRef) -> frozenset[str]:
    """The finding's own work: its entity, unless that is a person or a repository."""
    return frozenset({entity_ref.id}) if entity_ref.kind in _WORK_KINDS else frozenset()


def _request_issue_ids(
    entity_ref: EntityRef, fact: FactEvent | None, task_keys: set[str]
) -> frozenset[str]:
    """The work a pull request's finding is about: its work item, and the issues it names.

    A request no work item claims is filed on its author, and a person is no
    work item: a blocker on IDP-6 never matched the author's id, so every such
    request read as a watermelon. The issues it names are the keys in its
    branch or title (``merge_request_links``), as its owner's rollup cell
    reads them (``_pull_request_drift``).
    """
    named = merge_requests_by_issue_key([fact], task_keys) if fact is not None else {}
    return _own_issue_ids(entity_ref) | frozenset(named)


async def _latest_merge_requests(
    time_series_repository: TimeSeriesRepository, tenant_id: str
) -> dict[tuple[str, str], FactEvent]:
    """The latest fact of every synced merge request, by ``(repo, id)``."""
    facts = await time_series_repository.list_recent_facts(
        tenant_id, sources=(MERGE_REQUEST_FACT_SOURCE,), limit=_RISK_FACT_SCAN_LIMIT
    )
    latest: dict[tuple[str, str], FactEvent] = {}
    for fact in sorted(facts, key=lambda item: (item.observed_at, item.ingested_at)):
        repo = _payload_str(fact.payload, "repo")
        pr_id = _payload_str(fact.payload, "id")
        if repo is not None and pr_id is not None:
            latest[(repo, pr_id)] = fact
    return latest


class _MergeRequests:
    """One read's merge requests and task keys, loaded once and only when a finding needs them."""

    def __init__(
        self,
        *,
        graph_repository: GraphRepository,
        time_series_repository: TimeSeriesRepository,
        tenant_id: str,
        as_of: date,
    ) -> None:
        self._graph_repository = graph_repository
        self._time_series_repository = time_series_repository
        self._tenant_id = tenant_id
        self._as_of = as_of
        self._latest: dict[tuple[str, str], FactEvent] | None = None
        self._task_keys: set[str] | None = None

    async def latest(self) -> dict[tuple[str, str], FactEvent]:
        if self._latest is None:
            self._latest = await _latest_merge_requests(
                self._time_series_repository, self._tenant_id
            )
        return self._latest

    async def issue_ids(
        self, rule_id: RiskRuleId, entity_ref: EntityRef, identifier: str
    ) -> frozenset[str]:
        """The work a recorded finding is about (``_request_issue_ids`` for a pull request)."""
        if rule_id is not RiskRuleId.PR_AGE:
            return _own_issue_ids(entity_ref)
        fact = (await self.latest()).get(_pull_request_ref_of(identifier))
        if fact is None:
            return _own_issue_ids(entity_ref)
        if self._task_keys is None:
            tasks = await self._graph_repository.list_nodes(
                self._tenant_id, NodeKind.TASK, as_of=self._as_of
            )
            self._task_keys = {node.id for node in tasks}
        return _request_issue_ids(entity_ref, fact, self._task_keys)


def _owns(
    owner_id: str,
    entity_ref: EntityRef,
    issue: GraphNode | None,
    assignees: Mapping[str, set[str]],
) -> bool:
    """Whether ``owner_id`` is the issue's assignee: a task's, or a work item's ``owner_id``."""
    if entity_ref.kind is NodeKind.WORK_ITEM:
        return _string_metadata(issue, "owner_id") == owner_id
    return owner_id in assignees.get(entity_ref.id, set())


def _issue_label(issue: GraphNode | None, issue_id: str) -> str:
    """An issue as a reason names it: its tracker key, else its name, else its id."""
    if issue is None:
        return issue_id
    key = _string_metadata(issue, "key")
    if key is not None:
        return key.strip()
    return issue_id if issue.kind is NodeKind.TASK else issue.name


# What each drift kind says on its owner's rollup cell (N3), N2-short: the
# issue's key and the disagreement, never anyone's reply.
_DRIFT_REASONS: dict[DriftFindingKind, str] = {
    DriftFindingKind.MERGED_ISSUE_OPEN: "{label} merged but still open in {tracker}",
    DriftFindingKind.DONE_WITH_FAILING_BUILD: "{label} done but its code fails to build",
    DriftFindingKind.SAID_IN_REVIEW_NO_MR: (
        "{label} said to be in review, but no open merge request names it"
    ),
    DriftFindingKind.ETA_DISAGREEMENT: "the ETAs given for {label} do not overlap",
    DriftFindingKind.SAID_DONE_NO_PR: "{label} marked done with no merge request",
    DriftFindingKind.CLAIMED_PROGRESS_NO_ACTIVITY: (
        "{label} reported in progress with no Git activity"
    ),
}


def _drift_reason(kind: DriftFindingKind, label: str, tracker: str) -> str:
    """``Signals disagree: CHK-17 merged but still open in Jira.``"""
    text = _DRIFT_REASONS.get(kind, "{label} does not match its signals")
    return f"Signals disagree: {text.format(label=label, tracker=tracker)}."


def _drift_key(finding: DriftFinding, project_id: str, as_of: date) -> str:
    child = finding.child_entity_ref.id if finding.child_entity_ref is not None else ""
    return (
        f"drift:{finding.kind.value}:{project_id}:{finding.entity_ref.id}:"
        f"{child}:{as_of.isoformat()}"
    )


def _drift_seen_key(finding: DriftFinding, project_id: str) -> str:
    """What makes a drift finding the same one on the next scan: its kind and what it is on."""
    child = finding.child_entity_ref.id if finding.child_entity_ref is not None else ""
    return f"{finding.kind.value}:{project_id}:{finding.entity_ref.id}:{child}"


@dataclass(frozen=True, kw_only=True)
class _DriftSeen:
    """The ``drift_seen`` facts up to the day read: when each finding opened and cleared."""

    facts: tuple[FactEvent, ...]

    def latest(self) -> dict[str, FactEvent]:
        found: dict[str, FactEvent] = {}
        for fact in sorted(self.facts, key=lambda item: (item.observed_at, item.ingested_at)):
            key = _payload_str(fact.payload, "key")
            if key is not None:
                found[key] = fact
        return found

    def open_in(self, project_id: str) -> dict[str, FactEvent]:
        return {
            key: fact
            for key, fact in self.latest().items()
            if _payload_str(fact.payload, "transition") == "opened"
            and _payload_str(fact.payload, "project_id") == project_id
        }

    def first_seen(self, key: str) -> datetime | None:
        fact = self.latest().get(key)
        if fact is None or _payload_str(fact.payload, "transition") != "opened":
            return None
        return _optional_datetime(_payload_str(fact.payload, "first_seen_at")) or fact.observed_at


def _first_seen(finding: DriftFinding, project_id: str, seen: _DriftSeen) -> DriftFinding:
    """The finding dated when the scan first saw it open; as detected now when it has not yet."""
    first = seen.first_seen(_drift_seen_key(finding, project_id))
    return replace(finding, detected_at=first) if first is not None else finding


def _threshold_for_rule(thresholds: RiskThresholds, rule_id: RiskRuleId) -> int:
    if rule_id is RiskRuleId.FEATURE_NO_PR:
        return thresholds.feature_no_pr_days
    if rule_id is RiskRuleId.PR_AGE:
        return thresholds.pr_age_days
    return thresholds.stale_days


def _severity_for_age(age_days: int, threshold_days: int) -> Rag:
    if threshold_days <= 0 or age_days >= threshold_days * 2:
        return Rag.RED
    return Rag.AMBER


def _rag_from_payload(value: str | None) -> Rag:
    if value is None:
        return Rag.AMBER
    try:
        return Rag(value)
    except ValueError:
        return Rag.AMBER


def _string_metadata(node: GraphNode | None, key: str) -> str | None:
    if node is None:
        return None
    value = node.metadata.get(key)
    return value if isinstance(value, str) and value.strip() else None


def _int_metadata(metadata: Mapping[str, JsonScalar], key: str) -> int | None:
    value = metadata.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _datetime_metadata(node: GraphNode, key: str) -> datetime | None:
    value = node.metadata.get(key)
    if not isinstance(value, str) or not value:
        return None
    return _optional_datetime(value)


def _optional_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _project_tasks(
    project_id: str,
    nodes_by_id: Mapping[str, GraphNode],
    contains_edges: Sequence[GraphEdge],
) -> dict[str, GraphNode]:
    """The project's issue-tracker tasks: its own, and those filed under its sprints."""
    parents = {project_id}
    for edge in contains_edges:
        child = nodes_by_id.get(edge.to_node_id)
        if edge.from_node_id == project_id and child is not None and child.kind is NodeKind.SPRINT:
            parents.add(child.id)
    tasks: dict[str, GraphNode] = {}
    for edge in contains_edges:
        child = nodes_by_id.get(edge.to_node_id)
        if edge.from_node_id in parents and child is not None and child.kind is NodeKind.TASK:
            tasks[child.id] = child
    return tasks


def _age_days(reference_at: datetime | None, as_of: date) -> int | None:
    if reference_at is None:
        return None
    return max(0, (as_of - reference_at.date()).days)


def _days(count: int) -> str:
    """'1 day', '3 days': a finding's reason is read as a sentence, never 'day(s)'."""
    return "1 day" if count == 1 else f"{count} days"


# The day count each rule's reason carries, as ``_work_item_findings`` and
# ``_pr_age_findings`` word it, and as findings recorded before ``_days`` did
# ("3 day(s)"). Each pattern is anchored to the end of its sentence, so a title
# that names a number of days is never taken for the count.
_RECORDED_DAYS = r"\d+ (?:days?|day\(s\))"
_REASON_DAYS: dict[RiskRuleId, re.Pattern[str]] = {
    RiskRuleId.FEATURE_NO_PR: re.compile(
        rf"(?<= has been active for ){_RECORDED_DAYS}(?= with no linked pull request\.$)"
    ),
    RiskRuleId.PR_AGE: re.compile(rf"(?<= has been open for ){_RECORDED_DAYS}(?=\.$)"),
    RiskRuleId.STALE_WORK_ITEM: re.compile(
        rf"(?<= has had no state change in ){_RECORDED_DAYS}(?=\.$)"
    ),
}


def _reason_at_age(rule_id: RiskRuleId, reason: str, age_days: int) -> str:
    """The reason a finding was recorded with, counting the days it has on the day read.

    The sentence is written when the finding opens, and the finding keeps ageing:
    "open for 3 days" beside an age of 5 reads as two ages for one finding. A
    sentence this does not recognise is returned as recorded.
    """
    pattern = _REASON_DAYS.get(rule_id)
    return pattern.sub(_days(age_days), reason, count=1) if pattern is not None else reason


def _parse_repo_list(value: JsonScalar) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    items: list[str] = []
    seen: set[str] = set()
    for raw_item in value.replace("\n", ",").split(","):
        item = raw_item.strip()
        if item and item not in seen:
            seen.add(item)
            items.append(item)
    return items


def _payload_str(payload: Mapping[str, JsonScalar], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _payload_int(payload: Mapping[str, JsonScalar], key: str) -> int | None:
    value = payload.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _payload_bool(payload: Mapping[str, JsonScalar], key: str) -> bool | None:
    value = payload.get(key)
    return value if isinstance(value, bool) else None


def _payload_datetime(payload: Mapping[str, JsonScalar], key: str) -> datetime | None:
    value = payload.get(key)
    return _optional_datetime(value) if isinstance(value, str) else None
