from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from uuid import uuid4

from core.application.build_sync import sync_builds
from core.application.sync_recording import recording_sync_failure, succeeded_cursor
from core.domain.errors import ProviderUnavailable
from core.domain.graph import (
    EdgeKind,
    EntityRef,
    FactEvent,
    GraphEdge,
    GraphNode,
    JsonScalar,
    NodeKind,
    RepoNode,
    SprintNode,
    Task,
)
from core.domain.graph import (
    Project as GraphProject,
)
from core.domain.integrations import (
    Commit,
    Issue,
    IssueChange,
    IssueChangeField,
    Project,
    PullRequest,
    Repo,
    SyncCursor,
    UserRef,
)
from core.domain.review_flow import labels_payload, review_timeline, timeline_payload
from core.ports.calendar import CalendarProvider
from core.ports.issue_tracker import IssueTracker
from core.ports.repositories import (
    GraphRepository,
    IdentityLinkRepository,
    SyncCursorRepository,
    TimeSeriesRepository,
)
from core.ports.vcs import VcsProvider


@dataclass(frozen=True, kw_only=True)
class SyncRunResult:
    connector: str
    scope: str
    items_synced: int
    cursor: SyncCursor


#: Issues whose history one sync target reads per tick; the rest wait a tick.
DEFAULT_CHANGES_PER_TICK = 200
#: How far back a target's first history read goes.
DEFAULT_CHANGES_BACKFILL_DAYS = 120


class IssueReadSyncService:
    connector = "issue"

    def __init__(
        self,
        *,
        issue_tracker: IssueTracker,
        graph_repository: GraphRepository,
        time_series_repository: TimeSeriesRepository,
        cursor_repository: SyncCursorRepository,
        identity_link_repository: IdentityLinkRepository | None = None,
        changes_per_tick: int = DEFAULT_CHANGES_PER_TICK,
        changes_backfill_days: int = DEFAULT_CHANGES_BACKFILL_DAYS,
    ) -> None:
        self._issue_tracker = issue_tracker
        self._graph_repository = graph_repository
        self._time_series_repository = time_series_repository
        self._cursor_repository = cursor_repository
        self._identity_link_repository = identity_link_repository
        self._changes_per_tick = changes_per_tick
        self._changes_backfill = timedelta(days=changes_backfill_days)

    async def sync_project(
        self,
        *,
        tenant_id: str,
        project_key: str,
        container_id: str | None = None,
        board_id: str | None = None,
        observed_at: datetime | None = None,
    ) -> SyncRunResult:
        observed = _timestamp(observed_at)
        scope = f"project:{project_key}"
        cursor = await self._cursor_repository.get_cursor(tenant_id, self.connector, scope)
        async with self._recording_failure(tenant_id, scope, cursor, observed):
            project = await self._sync_project_node(tenant_id, project_key, container_id)
            sprints = (
                await self._sync_sprint_nodes(tenant_id, project.id, board_id)
                if board_id is not None
                else []
            )
            issues = await self._issue_tracker.list_issues_updated_since(
                tenant_id,
                project_key,
                cursor,
            )

            developers = await self._developers_by_tracker_account(tenant_id)
            for issue in issues:
                await self._sync_issue(issue, project, sprints, observed, developers)

            next_cursor = _next_cursor(
                cursor, (_issue_updated_at(issue, observed) for issue in issues)
            )

            async def search_project(since: SyncCursor) -> list[Issue]:
                return await self._issue_tracker.list_issues_updated_since(
                    tenant_id, project_key, since
                )

            next_cursor = await self._read_issue_changes(
                tenant_id=tenant_id,
                previous=cursor,
                current=next_cursor,
                synced=issues,
                search=search_project,
                fallback_project_key=project.id,
                developers=developers,
                observed_at=observed,
            )
            recorded_cursor = succeeded_cursor(next_cursor, observed, len(issues))
            await self._cursor_repository.record_cursor(
                tenant_id,
                self.connector,
                scope,
                recorded_cursor,
            )
        return SyncRunResult(
            connector=self.connector,
            scope=scope,
            items_synced=len(issues),
            cursor=recorded_cursor,
        )

    async def sync_query(
        self,
        *,
        tenant_id: str,
        jql: str,
        target_node_id: str,
        target_node_kind: NodeKind,
        cursor_scope: str,
        board_id: str | None = None,
        observed_at: datetime | None = None,
    ) -> SyncRunResult:
        observed = _timestamp(observed_at)
        cursor = await self._cursor_repository.get_cursor(tenant_id, self.connector, cursor_scope)
        async with self._recording_failure(tenant_id, cursor_scope, cursor, observed):
            target = await self._sync_target_node(tenant_id, target_node_id, target_node_kind)
            sprints = (
                await self._sync_sprint_nodes(tenant_id, target.id, board_id)
                if board_id is not None and target.kind is NodeKind.PROJECT
                else []
            )
            issues = await self._issue_tracker.list_issues_for_query(tenant_id, jql, cursor)

            developers = await self._developers_by_tracker_account(tenant_id)
            for issue in issues:
                await self._sync_issue(issue, target, sprints, observed, developers)

            next_cursor = _next_cursor(
                cursor, (_issue_updated_at(issue, observed) for issue in issues)
            )

            async def search_query(since: SyncCursor) -> list[Issue]:
                return await self._issue_tracker.list_issues_for_query(tenant_id, jql, since)

            next_cursor = await self._read_issue_changes(
                tenant_id=tenant_id,
                previous=cursor,
                current=next_cursor,
                synced=issues,
                search=search_query,
                fallback_project_key=target.id,
                developers=developers,
                observed_at=observed,
            )
            recorded_cursor = succeeded_cursor(next_cursor, observed, len(issues))
            await self._cursor_repository.record_cursor(
                tenant_id,
                self.connector,
                cursor_scope,
                recorded_cursor,
            )
        return SyncRunResult(
            connector=self.connector,
            scope=cursor_scope,
            items_synced=len(issues),
            cursor=recorded_cursor,
        )

    def _recording_failure(
        self, tenant_id: str, scope: str, cursor: SyncCursor, attempted_at: datetime
    ) -> AbstractAsyncContextManager[None]:
        return recording_sync_failure(
            self._cursor_repository,
            tenant_id=tenant_id,
            connector=self.connector,
            scope=scope,
            cursor=cursor,
            attempted_at=attempted_at,
        )

    async def _sync_project_node(
        self,
        tenant_id: str,
        project_key: str,
        container_id: str | None,
    ) -> GraphProject:
        projects = await self._issue_tracker.list_projects(tenant_id)
        project = _project_for_key(projects, project_key)
        node = GraphProject(
            tenant_id=tenant_id,
            id=project.key,
            name=project.name,
            metadata={
                **_scalar_mapping(project.metadata),
                "key": project.key,
                "external_id": project.id,
            },
        )
        await self._graph_repository.upsert_node(node)
        if container_id:
            await self._graph_repository.add_edge(
                GraphEdge(
                    tenant_id=tenant_id,
                    from_node_id=container_id,
                    to_node_id=node.id,
                    kind=EdgeKind.CONTAINS,
                )
            )
        return node

    async def _sync_target_node(
        self,
        tenant_id: str,
        target_node_id: str,
        target_node_kind: NodeKind,
    ) -> GraphNode:
        node = await self._graph_repository.get_node(tenant_id, target_node_id)
        if node is None:
            node = GraphNode(
                tenant_id=tenant_id,
                id=target_node_id,
                kind=target_node_kind,
                name=target_node_id,
            )
            await self._graph_repository.upsert_node(node)
        return node

    async def _sync_sprint_nodes(
        self,
        tenant_id: str,
        project_id: str,
        board_id: str,
    ) -> list[SprintNode]:
        sprint_nodes: list[SprintNode] = []
        for sprint in await self._issue_tracker.list_sprints(tenant_id, board_id):
            node = SprintNode(
                tenant_id=sprint.tenant_id,
                id=sprint.id,
                name=sprint.name,
                metadata={
                    **_scalar_mapping(sprint.metadata),
                    "board_id": sprint.board_id,
                    "state": sprint.state,
                    "starts_at": _datetime_iso(sprint.starts_at),
                    "ends_at": _datetime_iso(sprint.ends_at),
                },
            )
            await self._graph_repository.upsert_node(node)
            await self._graph_repository.add_edge(
                GraphEdge(
                    tenant_id=tenant_id,
                    from_node_id=project_id,
                    to_node_id=node.id,
                    kind=EdgeKind.CONTAINS,
                )
            )
            sprint_nodes.append(node)
        return sprint_nodes

    async def _sync_issue(
        self,
        issue: Issue,
        parent: GraphNode,
        sprints: list[SprintNode],
        observed_at: datetime,
        developers: Mapping[str, str],
    ) -> None:
        member_id = (
            developers.get(issue.assignee.external_id) if issue.assignee is not None else None
        )
        project_key = _project_key_for_issue(issue, parent.id)
        await self._graph_repository.upsert_node(
            issue_task_node(
                issue, project_key=project_key, member_id=member_id, developers=developers
            )
        )
        await self._graph_repository.add_edge(
            GraphEdge(
                tenant_id=issue.tenant_id,
                from_node_id=_issue_parent_id(issue, parent.id, sprints),
                to_node_id=issue.key,
                kind=EdgeKind.CONTAINS,
            )
        )
        if member_id is not None:
            await self._graph_repository.add_edge(
                GraphEdge(
                    tenant_id=issue.tenant_id,
                    from_node_id=member_id,
                    to_node_id=issue.key,
                    kind=EdgeKind.ASSIGNED_TO,
                )
            )
        await self._time_series_repository.append_fact_once(
            issue_fact(issue, project_key=project_key, observed_at=observed_at)
        )

    async def _read_issue_changes(
        self,
        *,
        tenant_id: str,
        previous: SyncCursor,
        current: SyncCursor,
        synced: list[Issue],
        search: Callable[[SyncCursor], Awaitable[list[Issue]]],
        fallback_project_key: str,
        developers: Mapping[str, str],
        observed_at: datetime,
    ) -> SyncCursor:
        """Read the history of the issues seen changed, as ``issue_change`` facts.

        Two times in the cursor's metadata say how far it got: every issue
        updated up to ``issue_changes_through`` has had its history read, and
        every change made up to ``issue_changes_since`` is recorded. While
        ``through`` is at or past the sync's own cursor, the issues this sync
        just returned are exactly the ones to read. A first read goes back the
        backfill window, and anything over the per tick budget waits for the
        next tick, found again by a search from ``through``; until that backlog
        is read, every history is read from ``since``, so no change made before
        an issue's turn is lost.

        Every target of the tenant's connection shares one marker per issue
        (``issue_history`` cursors): an issue already read through its update,
        or being read by another target, is not read again, and only this
        target's own reads count against its budget. A history that cannot be
        read stops the pass where it got to, for the next tick; after
        ``MAX_HISTORY_FAILURES`` in a row the issue is skipped, kept in
        ``issue_changes_skipped`` with where its history stands, and tried again
        once a day. It never fails the sync.
        """
        if self._changes_per_tick <= 0:
            return current
        through = _metadata_datetime(previous.metadata, ISSUE_CHANGES_THROUGH_KEY)
        since = _metadata_datetime(previous.metadata, ISSUE_CHANGES_SINCE_KEY)
        if through is None or since is None:
            through = since = observed_at - self._changes_backfill
            # A first sync read every issue of the target; a later one only
            # the issues changed since its cursor.
            caught_up = previous.updated_at is None
        else:
            caught_up = previous.updated_at is None or through >= _timestamp(previous.updated_at)
        state = _HistoryState.from_metadata(previous.metadata)
        try:
            candidates = synced if caught_up else await search(SyncCursor(updated_at=through))
        except ProviderUnavailable:
            return _with_changes_read(
                current, through=through, since=since, waiting=None, state=state
            )
        start = through
        pending = sorted(
            (issue for issue in candidates if _issue_updated_at(issue, observed_at) > start),
            key=lambda issue: _issue_updated_at(issue, observed_at),
        )
        reading = _HistoryPass(
            tracker=self._issue_tracker,
            facts=self._time_series_repository,
            markers=_HistoryMarkers(self._cursor_repository, tenant_id),
            tenant_id=tenant_id,
            since=since,
            state=state,
            members=developers,
            fallback_project_key=fallback_project_key,
            observed_at=observed_at,
            budget=self._changes_per_tick,
        )
        await reading.retry_skipped({issue.key for issue in pending})
        done = _settled_run(pending, await reading.read(pending), observed_at)
        if done:
            through = _issue_updated_at(pending[done - 1], observed_at)
        waiting = len(pending) - done
        if waiting == 0:
            # Everything seen changed is read: what the search or the sync saw
            # up to its newest issue is recorded.
            newest = _timestamp(current.updated_at) if current.updated_at is not None else through
            through = since = max(through, newest)
        return _with_changes_read(
            current, through=through, since=since, waiting=waiting, state=state
        )

    async def _developers_by_tracker_account(self, tenant_id: str) -> dict[str, str]:
        return await developers_by_tracker_account(
            self._graph_repository, self._identity_link_repository, tenant_id
        )


ISSUE_FACT_SOURCE = IssueReadSyncService.connector
#: A field change read from the tracker's history of an issue, on the task.
ISSUE_CHANGE_FACT_SOURCE = "issue_change"
#: In an issue sync cursor's metadata: every issue updated up to this time has
#: had its history read.
ISSUE_CHANGES_THROUGH_KEY = "issue_changes_through"
#: Every change made up to this time, on any issue of the target, is recorded.
ISSUE_CHANGES_SINCE_KEY = "issue_changes_since"
#: How many issues seen changed still wait for their history to be read.
ISSUE_CHANGES_WAITING_KEY = "issue_changes_waiting"
#: JSON, issue key -> history reads failed in a row (below the skip).
ISSUE_CHANGES_FAILURES_KEY = "issue_changes_failures"
#: JSON, issue key -> {since, tried, project_key}: issues whose history is skipped.
ISSUE_CHANGES_SKIPPED_KEY = "issue_changes_skipped"
#: Failed reads in a row after which an issue's history is skipped.
MAX_HISTORY_FAILURES = 3
#: How often a skipped issue's history is tried again.
HISTORY_RETRY_AFTER = timedelta(days=1)
#: The per-issue markers every target of a tenant's connection shares.
ISSUE_HISTORY_MARKER_CONNECTOR = "issue_history"
# A claim older than this is a reader that died: another target may take it.
_CLAIM_LEASE = timedelta(minutes=10)
_SWAP_ATTEMPTS = 3
# Histories are read from a little before ``since``; a re-read change is one fact.
_CHANGES_MARGIN = timedelta(minutes=1)


def issue_change_fact(
    tenant_id: str,
    key: str,
    change: IssueChange,
    *,
    project_key: str,
    members: Mapping[str, str],
) -> FactEvent:
    """One field change as a fact on the task, its author mapped onto a member.

    The fact belongs to the work item, never to the person: an author who is
    a member is named by member id, one who is not keeps the tracker's
    account id, and no name is kept. Values are names, keys, dates, numbers or
    account ids; a summary or description change carries none.
    """
    payload: dict[str, JsonScalar] = {
        "key": key,
        "field": change.field.value,
        "from": change.from_value,
        "to": change.to_value,
        "project_key": project_key,
        "history_id": change.history_id,
    }
    if change.author is not None:
        member_id = members.get(change.author.external_id)
        if member_id is not None:
            payload["author_member_id"] = member_id
        else:
            payload["unlinked_author_id"] = change.author.external_id
    if change.field is IssueChangeField.ASSIGNEE:
        for side, account in (("from", change.from_value), ("to", change.to_value)):
            if account is not None and (member := members.get(account)) is not None:
                payload[f"{side}_member_id"] = member
    return FactEvent(
        tenant_id=tenant_id,
        source=ISSUE_CHANGE_FACT_SOURCE,
        entity_ref=EntityRef(tenant_id=tenant_id, kind=NodeKind.TASK, id=key),
        payload=payload,
        observed_at=_timestamp(change.at),
        correlation_id=(
            f"{ISSUE_CHANGE_FACT_SOURCE}:{tenant_id}:{key}:{change.history_id}:{change.field.value}"
        ),
    )


class _Read(StrEnum):
    """How one issue's turn in the pass ended."""

    #: Its history is recorded through this update, or it is skipped.
    SETTLED = "settled"
    #: Another target of the connection is reading it.
    ELSEWHERE = "elsewhere"
    #: Its history could not be read: the pass stops here for this tick.
    HELD = "held"


@dataclass(kw_only=True)
class _HistoryPass:
    """One target's history reads in one tick, within its budget."""

    tracker: IssueTracker
    facts: TimeSeriesRepository
    markers: _HistoryMarkers
    tenant_id: str
    since: datetime
    state: _HistoryState
    members: Mapping[str, str]
    fallback_project_key: str
    observed_at: datetime
    budget: int
    #: Only the reads this target makes count against its budget.
    reads: int = 0

    async def retry_skipped(self, seen: set[str]) -> None:
        """Try again, once a day, a skipped issue nobody changed since."""
        for key, skipped in sorted(self.state.skipped.items()):
            if self.reads >= self.budget:
                return
            if key in seen or self.observed_at - skipped.tried < HISTORY_RETRY_AFTER:
                continue
            if await self._record(key, skipped.since, skipped.project_key):
                del self.state.skipped[key]
            else:
                self.state.skipped[key] = replace(skipped, tried=self.observed_at)

    async def read(self, pending: list[Issue]) -> list[bool]:
        """Whether each issue, oldest first, is settled, as far as the pass got."""
        settled: list[bool] = []
        elsewhere: list[int] = []
        for index, issue in enumerate(pending):
            updated = _issue_updated_at(issue, self.observed_at)
            # Issues updated at the same moment are read together: the cursor is a time.
            if self.reads >= self.budget and (
                index == 0 or _issue_updated_at(pending[index - 1], self.observed_at) != updated
            ):
                break
            outcome = await self._read_one(issue, updated)
            settled.append(outcome is _Read.SETTLED)
            if outcome is _Read.ELSEWHERE:
                elsewhere.append(index)
            elif outcome is _Read.HELD:
                break
        for index in elsewhere:
            # The other target may have finished meanwhile.
            read_through = await self.markers.read_through(pending[index].key)
            updated = _issue_updated_at(pending[index], self.observed_at)
            settled[index] = read_through is not None and read_through >= updated
        return settled

    async def _read_one(self, issue: Issue, updated: datetime) -> _Read:
        claim = await self.markers.claim(issue.key, updated, self.observed_at)
        if claim is None:
            # Already read through this update, by this target or another.
            return _Read.SETTLED
        if not claim:
            return _Read.ELSEWHERE
        skipped = self.state.skipped.get(issue.key)
        since = min(self.since, skipped.since) if skipped is not None else self.since
        project_key = _project_key_for_issue(issue, self.fallback_project_key)
        if await self._record(issue.key, since, project_key):
            await self.markers.finish(issue.key, updated, claim)
            self.state.failures.pop(issue.key, None)
            self.state.skipped.pop(issue.key, None)
            return _Read.SETTLED
        await self.markers.release(issue.key, claim)
        if skipped is not None:
            # Skipped before: it waits for tomorrow's retry, holding nothing.
            self.state.skipped[issue.key] = replace(skipped, tried=self.observed_at)
            return _Read.SETTLED
        failures = self.state.failures.get(issue.key, 0) + 1
        if failures < MAX_HISTORY_FAILURES:
            self.state.failures[issue.key] = failures
            return _Read.HELD
        self.state.failures.pop(issue.key, None)
        self.state.skipped[issue.key] = _SkippedIssue(
            since=since, tried=self.observed_at, project_key=project_key
        )
        _warn_history_skipped(self.tenant_id, issue.key, failures)
        return _Read.SETTLED

    async def _record(self, key: str, since: datetime, project_key: str) -> bool:
        """Append the issue's changes after ``since``; False when its history cannot be read."""
        self.reads += 1
        try:
            changes = await self.tracker.list_issue_changes(
                self.tenant_id, key, since - _CHANGES_MARGIN
            )
        except ProviderUnavailable:
            return False
        for change in changes:
            await self.facts.append_fact_once(
                issue_change_fact(
                    self.tenant_id, key, change, project_key=project_key, members=self.members
                )
            )
        return True


def _settled_run(pending: list[Issue], settled: list[bool], observed_at: datetime) -> int:
    """How many issues, oldest first, are settled without a gap or a split moment."""
    done = 0
    while done < len(settled) and settled[done]:
        done += 1
    # Never stop between issues updated at the same moment.
    while 0 < done < len(pending) and _issue_updated_at(
        pending[done], observed_at
    ) == _issue_updated_at(pending[done - 1], observed_at):
        done -= 1
    return done


def _with_changes_read(
    cursor: SyncCursor,
    *,
    through: datetime,
    since: datetime,
    waiting: int | None,
    state: _HistoryState,
) -> SyncCursor:
    metadata: dict[str, JsonScalar] = {
        key: value
        for key, value in cursor.metadata.items()
        if key not in (ISSUE_CHANGES_FAILURES_KEY, ISSUE_CHANGES_SKIPPED_KEY)
    }
    metadata[ISSUE_CHANGES_THROUGH_KEY] = through.isoformat()
    metadata[ISSUE_CHANGES_SINCE_KEY] = since.isoformat()
    if waiting is not None:
        metadata[ISSUE_CHANGES_WAITING_KEY] = waiting
    metadata.update(state.to_metadata())
    return replace(cursor, metadata=metadata)


@dataclass(frozen=True, kw_only=True)
class _SkippedIssue:
    #: Changes up to here are recorded; its next read starts here.
    since: datetime
    tried: datetime
    project_key: str


@dataclass(kw_only=True)
class _HistoryState:
    """The failing and skipped issues a target's cursor keeps, read and written as JSON."""

    failures: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, _SkippedIssue] = field(default_factory=dict)

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, JsonScalar]) -> _HistoryState:
        failures = {
            key: count
            for key, count in _json_object(metadata.get(ISSUE_CHANGES_FAILURES_KEY)).items()
            if isinstance(count, int) and not isinstance(count, bool)
        }
        skipped: dict[str, _SkippedIssue] = {}
        for key, value in _json_object(metadata.get(ISSUE_CHANGES_SKIPPED_KEY)).items():
            entry = value if isinstance(value, dict) else {}
            since = _metadata_datetime(entry, "since")
            tried = _metadata_datetime(entry, "tried")
            project_key = entry.get("project_key")
            if since is not None and tried is not None and isinstance(project_key, str):
                skipped[key] = _SkippedIssue(since=since, tried=tried, project_key=project_key)
        return cls(failures=failures, skipped=skipped)

    def to_metadata(self) -> dict[str, JsonScalar]:
        metadata: dict[str, JsonScalar] = {}
        if self.failures:
            metadata[ISSUE_CHANGES_FAILURES_KEY] = json.dumps(self.failures, sort_keys=True)
        if self.skipped:
            metadata[ISSUE_CHANGES_SKIPPED_KEY] = json.dumps(
                {
                    key: {
                        "since": item.since.isoformat(),
                        "tried": item.tried.isoformat(),
                        "project_key": item.project_key,
                    }
                    for key, item in self.skipped.items()
                },
                sort_keys=True,
            )
        return metadata


def _json_object(value: object) -> dict[str, object]:
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _warn_history_skipped(tenant_id: str, key: str, failures: int) -> None:
    """One warning per skipped issue: its key and count, never the tracker's text."""
    # Imported here, as in sync_recording: the workflow sandbox refuses
    # structlog's import-time randomness.
    import structlog

    structlog.get_logger(__name__).warning(
        "issue_history_skipped", tenant_id=tenant_id, issue_key=key, failed_reads=failures
    )


@dataclass(frozen=True, kw_only=True)
class _Marker:
    """One issue's history marker: read through when, and who is reading it now."""

    read: datetime | None = None
    #: The update a target is reading through, when it claimed it, and its token.
    claim: datetime | None = None
    at: datetime | None = None
    by: str | None = None

    @classmethod
    def from_cursor(cls, cursor: SyncCursor) -> _Marker:
        values = _json_object(cursor.value)
        token = values.get("by")
        return cls(
            read=_metadata_datetime(values, "read"),
            claim=_metadata_datetime(values, "claim"),
            at=_metadata_datetime(values, "at"),
            by=token if isinstance(token, str) else None,
        )

    def to_cursor(self) -> SyncCursor:
        def iso(value: datetime | None) -> str | None:
            return value.isoformat() if value is not None else None

        value = json.dumps(
            {"read": iso(self.read), "claim": iso(self.claim), "at": iso(self.at), "by": self.by},
            sort_keys=True,
        )
        return SyncCursor(value=value, updated_at=self.read)


@dataclass(frozen=True)
class _HistoryMarkers:
    """Per-issue markers shared by every target of the tenant's connection.

    A target claims an issue before reading its history, with one conditional
    write, so two targets running at once never both read it: the second
    finds it claimed. A claim older than the lease is a reader that died.
    """

    cursors: SyncCursorRepository
    tenant_id: str

    async def claim(self, key: str, updated: datetime, now: datetime) -> str | None:
        """A token when this target may read it; None when read through ``updated``; "" busy."""
        for _attempt in range(_SWAP_ATTEMPTS):
            stored = await self._get(key)
            marker = _Marker.from_cursor(stored)
            if marker.read is not None and marker.read >= updated:
                return None
            if (
                marker.by is not None
                and marker.at is not None
                and marker.claim is not None
                and marker.claim >= updated
                and now - marker.at < _CLAIM_LEASE
            ):
                return ""
            token = uuid4().hex
            claimed = replace(marker, claim=updated, at=now, by=token)
            if await self._swap(key, stored.value, claimed):
                return token
        return ""

    async def finish(self, key: str, updated: datetime, token: str) -> None:
        """Mark it read through ``updated``, and end this target's claim."""
        for _attempt in range(_SWAP_ATTEMPTS):
            stored = await self._get(key)
            marker = _Marker.from_cursor(stored)
            read = max(marker.read, updated) if marker.read is not None else updated
            done = replace(marker, read=read)
            if marker.by == token:
                done = replace(done, claim=None, at=None, by=None)
            if await self._swap(key, stored.value, done):
                return

    async def release(self, key: str, token: str) -> None:
        """End this target's claim without marking anything read."""
        for _attempt in range(_SWAP_ATTEMPTS):
            stored = await self._get(key)
            marker = _Marker.from_cursor(stored)
            if marker.by != token:
                return
            if await self._swap(key, stored.value, replace(marker, claim=None, at=None, by=None)):
                return

    async def read_through(self, key: str) -> datetime | None:
        return _Marker.from_cursor(await self._get(key)).read

    async def _get(self, key: str) -> SyncCursor:
        return await self.cursors.get_cursor(
            self.tenant_id, ISSUE_HISTORY_MARKER_CONNECTOR, f"issue:{key}"
        )

    async def _swap(self, key: str, expected: str | None, marker: _Marker) -> bool:
        return await self.cursors.swap_cursor(
            self.tenant_id,
            ISSUE_HISTORY_MARKER_CONNECTOR,
            f"issue:{key}",
            expected,
            marker.to_cursor(),
        )


def _metadata_datetime(metadata: Mapping[str, object], key: str) -> datetime | None:
    value = metadata.get(key)
    if not isinstance(value, str) or not value:
        return None
    try:
        return _timestamp(datetime.fromisoformat(value))
    except ValueError:
        return None


def issue_task_node(
    issue: Issue,
    *,
    project_key: str,
    member_id: str | None,
    developers: Mapping[str, str] | None = None,
) -> Task:
    """The task node the issue sync stores for ``issue``.

    The reporter and creator stay tracker account ids; one who is a member is
    also named by member id (``reporter_member_id``, ``creator_member_id``).
    """
    metadata: dict[str, JsonScalar] = {
        **_scalar_mapping(issue.metadata),
        "key": issue.key,
        "state": issue.state.value,
        "project_key": project_key,
        # When the tracker last changed the issue: lets a scan of its text skip it.
        "updated_at": issue.updated_at.isoformat() if issue.updated_at is not None else None,
    }
    for role in ("reporter", "creator"):
        account = issue.metadata.get(f"{role}_id")
        member = (developers or {}).get(account) if isinstance(account, str) else None
        if member is not None:
            metadata[f"{role}_member_id"] = member
    if issue.assignee is not None and member_id is None:
        # Nobody is linked to this tracker account yet. It stays on the issue,
        # not as a person: a developer node would show up as a persona and be
        # sent check-in DMs it can never receive.
        metadata["unlinked_assignee_id"] = issue.assignee.external_id
        metadata["unlinked_assignee_name"] = issue.assignee.display_name
    return Task(tenant_id=issue.tenant_id, id=issue.key, name=issue.title, metadata=metadata)


def issue_fact(issue: Issue, *, project_key: str, observed_at: datetime) -> FactEvent:
    """The issue fact the sync appends, keyed so a re-read of the same update is one fact."""
    issue_observed_at = _issue_updated_at(issue, observed_at)
    return FactEvent(
        tenant_id=issue.tenant_id,
        source=ISSUE_FACT_SOURCE,
        entity_ref=EntityRef(tenant_id=issue.tenant_id, kind=NodeKind.TASK, id=issue.key),
        payload=_issue_fact_payload(issue, project_key),
        observed_at=issue_observed_at,
        correlation_id=(
            f"{ISSUE_FACT_SOURCE}:{issue.tenant_id}:{issue.key}:{issue_observed_at.isoformat()}"
        ),
    )


async def developers_by_tracker_account(
    graph_repository: GraphRepository,
    identity_link_repository: IdentityLinkRepository | None,
    tenant_id: str,
) -> dict[str, str]:
    """Tracker account id -> member id: identity links, else a member with that id.

    Members are keyed by their chat id; the tracker only knows its own
    account ids. Without this map every assignee became a second developer
    node beside the real member, and that member's own views never saw the
    issue. An account that is not in the map is not a member.
    """
    members = {
        node.id: node.id
        for node in await graph_repository.list_nodes(tenant_id, NodeKind.DEVELOPER)
    }
    if identity_link_repository is not None:
        for link in await identity_link_repository.list_identity_links(tenant_id):
            if link.jira_account_id:
                members[link.jira_account_id] = link.developer_id
    return members


async def record_issue_as_synced(
    issue: Issue,
    *,
    graph_repository: GraphRepository,
    time_series_repository: TimeSeriesRepository | None,
    identity_link_repository: IdentityLinkRepository | None,
    observed_at: datetime,
) -> None:
    """Store one issue read from the tracker exactly as the next issue sync will.

    The same task node, assignment edge and issue fact (``append_fact_once`` on
    the sync's key, so the sync later adds no second fact for the same update).
    Only the containment edge is left alone: the issue keeps the project or
    sprint the sync filed it under. Used right after OpenProgram writes to the
    tracker, so its own copy does not wait for the next sync.
    """
    existing = await graph_repository.get_node(issue.tenant_id, issue.key)
    fallback_key = existing.metadata.get("project_key") if existing is not None else None
    project_key = _project_key_for_issue(
        issue,
        fallback_key
        if isinstance(fallback_key, str) and fallback_key
        else issue.key.rsplit("-", 1)[0],
    )
    developers = await developers_by_tracker_account(
        graph_repository, identity_link_repository, issue.tenant_id
    )
    member_id = developers.get(issue.assignee.external_id) if issue.assignee is not None else None
    await graph_repository.upsert_node(
        issue_task_node(issue, project_key=project_key, member_id=member_id, developers=developers)
    )
    if member_id is not None:
        await graph_repository.add_edge(
            GraphEdge(
                tenant_id=issue.tenant_id,
                from_node_id=member_id,
                to_node_id=issue.key,
                kind=EdgeKind.ASSIGNED_TO,
            )
        )
    if time_series_repository is not None:
        await time_series_repository.append_fact_once(
            issue_fact(issue, project_key=project_key, observed_at=observed_at)
        )


class VcsReadSyncService:
    connector = "vcs"

    def __init__(
        self,
        *,
        vcs_provider: VcsProvider,
        graph_repository: GraphRepository,
        time_series_repository: TimeSeriesRepository,
        cursor_repository: SyncCursorRepository,
        identity_link_repository: IdentityLinkRepository | None = None,
    ) -> None:
        self._vcs_provider = vcs_provider
        self._graph_repository = graph_repository
        self._time_series_repository = time_series_repository
        self._cursor_repository = cursor_repository
        self._identity_link_repository = identity_link_repository

    async def sync_repo(
        self,
        *,
        tenant_id: str,
        repo_name: str,
        container_ids: tuple[str, ...] = (),
        observed_at: datetime | None = None,
    ) -> SyncRunResult:
        observed = _timestamp(observed_at)
        scope = f"repo:{repo_name}"
        cursor = await self._cursor_repository.get_cursor(tenant_id, self.connector, scope)
        async with recording_sync_failure(
            self._cursor_repository,
            tenant_id=tenant_id,
            connector=self.connector,
            scope=scope,
            cursor=cursor,
            attempted_at=observed,
        ):
            repo = await self._sync_repo_node(tenant_id, repo_name)
            for container_id in container_ids:
                await self._link_repo_container(tenant_id, container_id, repo.id)
            commits = await self._vcs_provider.list_commits(tenant_id, repo_name, cursor)
            # A cursor from before request histories were read re-reads the
            # requests once, so the merged ones get their stage times too.
            pull_requests = await self._vcs_provider.list_pull_requests(
                tenant_id, repo_name, cursor if _has_read_histories(cursor) else None
            )

            members = await self._members_by_vcs_identity(tenant_id)
            for commit in commits:
                await self._append_commit_fact(commit, repo.ref, members)
            for pull_request in pull_requests:
                await self._append_pull_request_fact(
                    pull_request, repo_name, repo.ref, observed, members
                )
            await sync_builds(
                self._vcs_provider, self._time_series_repository, repo_name, repo.ref, observed
            )

            timestamps = [
                *(commit.committed_at for commit in commits),
                *(
                    _pull_request_updated_at(pull_request, observed)
                    for pull_request in pull_requests
                ),
            ]
            next_cursor = _next_cursor(cursor, timestamps)
            next_cursor = replace(
                next_cursor,
                metadata={**next_cursor.metadata, PULL_REQUEST_HISTORY_CURSOR_KEY: True},
            )
            item_count = len(commits) + len(pull_requests)
            recorded_cursor = succeeded_cursor(next_cursor, observed, item_count)
            await self._cursor_repository.record_cursor(
                tenant_id,
                self.connector,
                scope,
                recorded_cursor,
            )
        return SyncRunResult(
            connector=self.connector,
            scope=scope,
            items_synced=item_count,
            cursor=recorded_cursor,
        )

    async def _sync_repo_node(self, tenant_id: str, repo_name: str) -> RepoNode:
        repos = await self._vcs_provider.list_repos(tenant_id)
        repo = _repo_for_name(repos, repo_name)
        node = RepoNode(
            tenant_id=tenant_id,
            id=repo.name,
            name=repo.name,
            metadata={
                **_scalar_mapping(repo.metadata),
                "external_id": repo.id,
                "default_branch": repo.default_branch,
            },
        )
        await self._graph_repository.upsert_node(node)
        return node

    async def _link_repo_container(self, tenant_id: str, container_id: str, repo_id: str) -> None:
        container = await self._graph_repository.get_node(tenant_id, container_id)
        if container is None:
            return
        await self._graph_repository.add_edge(
            GraphEdge(
                tenant_id=tenant_id,
                from_node_id=container.id,
                to_node_id=repo_id,
                kind=EdgeKind.CONTAINS,
            )
        )

    async def _members_by_vcs_identity(self, tenant_id: str) -> dict[str, str]:
        """Lower-cased git login or commit email -> member id.

        Members are keyed by their chat id. A provider reports a merge request's
        author by login and a commit's author by the email on the commit, so the
        login comes from the identity link's ``vcs_username`` and the email from
        the member's directory profile. Without this every author became a
        second (and for commits a third) developer node beside the member, and
        none of the member's own views or risk owners saw their git activity.
        """
        members: dict[str, str] = {}
        for node in await self._graph_repository.list_nodes(tenant_id, NodeKind.DEVELOPER):
            members.setdefault(node.id.strip().lower(), node.id)
            email = node.metadata.get("email")
            if isinstance(email, str) and email.strip():
                members.setdefault(email.strip().lower(), node.id)
        if self._identity_link_repository is not None:
            for link in await self._identity_link_repository.list_identity_links(tenant_id):
                if link.vcs_username:
                    members[link.vcs_username.strip().lower()] = link.developer_id
        return members

    async def _append_commit_fact(
        self, commit: Commit, repo_ref: EntityRef, members: Mapping[str, str]
    ) -> None:
        member = _linked_member(commit.author, members)
        await self._time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=commit.tenant_id,
                source="vcs_commit",
                entity_ref=_author_or_repo_ref(commit.tenant_id, repo_ref, member),
                payload={
                    "repo": commit.repo,
                    "sha": commit.sha,
                    "message": commit.message,
                    **_unlinked_author(commit.author, member),
                },
                observed_at=_timestamp(commit.committed_at),
                correlation_id=f"vcs:commit:{commit.tenant_id}:{commit.repo}:{commit.sha}",
            )
        )

    async def _append_pull_request_fact(
        self,
        pull_request: PullRequest,
        repo_name: str,
        repo_ref: EntityRef,
        observed_at: datetime,
        members: Mapping[str, str],
    ) -> None:
        member = _linked_member(pull_request.author, members)
        pull_request_observed_at = _pull_request_updated_at(pull_request, observed_at)
        await self._time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=pull_request.tenant_id,
                source="vcs_pull_request",
                entity_ref=_author_or_repo_ref(pull_request.tenant_id, repo_ref, member),
                payload={
                    "repo": repo_name,
                    "id": pull_request.id,
                    "title": pull_request.title,
                    "merged": pull_request.merged,
                    "opened_at": _datetime_iso(pull_request.opened_at or pull_request.updated_at),
                    **_pull_request_state(pull_request),
                    **_pull_request_flow_fields(pull_request),
                    **_unlinked_author(pull_request.author, member),
                },
                observed_at=pull_request_observed_at,
                # A fact with the request's history read is its own fact for the
                # same update: the one-time re-read must not be dropped as a
                # duplicate of the fact written before histories were read.
                correlation_id=(
                    f"vcs:pull_request:{pull_request.tenant_id}:{repo_name}:"
                    f"{pull_request.id}:{pull_request_observed_at.isoformat()}"
                    f"{':history' if pull_request.events is not None else ''}"
                ),
            )
        )


class CalendarReadSyncService:
    connector = "calendar"

    def __init__(
        self,
        *,
        calendar_provider: CalendarProvider,
        time_series_repository: TimeSeriesRepository,
        cursor_repository: SyncCursorRepository,
    ) -> None:
        self._calendar_provider = calendar_provider
        self._time_series_repository = time_series_repository
        self._cursor_repository = cursor_repository

    async def sync_user(
        self,
        *,
        user: UserRef,
        start: date,
        end: date,
        observed_at: datetime | None = None,
    ) -> SyncRunResult:
        scope = f"user:{user.external_id}"
        return SyncRunResult(
            connector=self.connector,
            scope=scope,
            items_synced=0,
            cursor=SyncCursor(),
        )


def _issue_fact_payload(issue: Issue, project_key: str) -> dict[str, JsonScalar]:
    payload: dict[str, JsonScalar] = {
        "key": issue.key,
        "title": issue.title,
        "state": issue.state.value,
        "project_key": project_key,
        "assignee_id": issue.assignee.external_id if issue.assignee else None,
    }
    # The tracker's own status name, type and size, when it reports them: the
    # delivery stages are read from the status name, so its history is kept.
    # The due date, fix versions and labels too, so a moved date or a release
    # or label change can be told from the timeline.
    for key in ("status", "issue_type", "story_points", "due_date", "fix_versions", "labels"):
        value = issue.metadata.get(key)
        if value is not None:
            payload[key] = value
    return payload


def _project_key_for_issue(issue: Issue, fallback: str) -> str:
    value = issue.metadata.get("project_key")
    return value if isinstance(value, str) and value else fallback


def _project_for_key(projects: list[Project], project_key: str) -> Project:
    for project in projects:
        if project.key == project_key:
            return project
    return Project(
        tenant_id=projects[0].tenant_id if projects else "",
        id=project_key,
        key=project_key,
        name=project_key,
    )


def _repo_for_name(repos: list[Repo], repo_name: str) -> Repo:
    for repo in repos:
        if repo.name == repo_name or repo.id == repo_name:
            return repo
    return Repo(tenant_id=repos[0].tenant_id if repos else "", id=repo_name, name=repo_name)


def _issue_parent_id(issue: Issue, project_id: str, sprints: list[SprintNode]) -> str:
    sprint_id = _matching_sprint_id(issue.metadata, sprints)
    return sprint_id or project_id


def _matching_sprint_id(
    metadata: Mapping[str, JsonScalar], sprints: list[SprintNode]
) -> str | None:
    sprint_ref = (
        _string_metadata(metadata, "sprint_id")
        or _string_metadata(metadata, "sprint")
        or _string_metadata(metadata, "sprint_name")
    )
    if sprint_ref is None:
        return None
    for sprint in sprints:
        if sprint.id == sprint_ref or sprint.name == sprint_ref:
            return sprint.id
    return None


def _linked_member(author: UserRef | None, members: Mapping[str, str]) -> UserRef | None:
    """The member a git author maps to, or None: an unlinked author is not a person.

    Recording an unlinked author as a developer of its own made GitLab's root
    user, CI bots and service accounts into personas that every check-in fan-out
    then tried, and failed, to DM.
    """
    if author is None:
        return None
    member_id = members.get(author.external_id.strip().lower())
    return replace(author, external_id=member_id) if member_id is not None else None


def _pull_request_state(pull_request: PullRequest) -> dict[str, JsonScalar]:
    """Provider-neutral state, draft flag, branch and link of a pull/merge request.

    GitLab reports opened/merged/closed/locked, GitHub open/closed plus a merge
    time. Without this a closed or draft request read as an ordinary open one.
    """
    metadata = pull_request.metadata
    raw_state = metadata.get("state")
    state = "merged" if pull_request.merged else "closed" if raw_state == "closed" else "open"
    values: dict[str, JsonScalar] = {"state": state, "draft": bool(metadata.get("draft"))}
    for key in ("source_branch", "target_branch", "build_sha", "web_url"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            values[key] = value
    return values


#: Set on a repository's cursor once a sync has read its requests with their
#: histories. A cursor without it predates that, so the next sync re-reads the
#: requests the cursor would skip (the newest page of them, as a first sync does).
PULL_REQUEST_HISTORY_CURSOR_KEY = "pull_request_history"


def _has_read_histories(cursor: SyncCursor) -> bool:
    return cursor.updated_at is None or cursor.metadata.get(PULL_REQUEST_HISTORY_CURSOR_KEY) is True


def _pull_request_flow_fields(pull_request: PullRequest) -> dict[str, JsonScalar]:
    """When it merged or closed, its labels, and the stage times its history gives.

    The history is summarised here, at sync, into the few times the stages are
    read from (``core.domain.review_flow``); the notes themselves are not kept.
    """
    values: dict[str, JsonScalar] = {}
    if pull_request.merged_at is not None:
        values["merged_at"] = pull_request.merged_at.isoformat()
    if pull_request.closed_at is not None:
        values["closed_at"] = pull_request.closed_at.isoformat()
    labels = labels_payload(pull_request.labels)
    if labels is not None:
        values["labels"] = labels
    if pull_request.events is not None:
        merged_at = pull_request.merged_at or (
            pull_request.updated_at if pull_request.merged else None
        )
        timeline = review_timeline(
            pull_request.events,
            author=pull_request.author.external_id,
            opened_at=pull_request.opened_at,
            draft=bool(pull_request.metadata.get("draft")),
            merged_at=merged_at,
        )
        values.update(timeline_payload(timeline))
    return values


def _unlinked_author(author: UserRef | None, member: UserRef | None) -> dict[str, JsonScalar]:
    """Who the provider says wrote it, kept on the repo's fact when no member is linked."""
    if author is None or member is not None:
        return {}
    return {"author": author.external_id, "author_name": author.display_name}


def _author_or_repo_ref(
    tenant_id: str,
    repo_ref: EntityRef,
    author: UserRef | None,
) -> EntityRef:
    if author is not None:
        return EntityRef(tenant_id=tenant_id, kind=NodeKind.DEVELOPER, id=author.external_id)
    return repo_ref


def _next_cursor(cursor: SyncCursor, timestamps: Iterable[datetime]) -> SyncCursor:
    latest = _timestamp(cursor.updated_at) if cursor.updated_at is not None else None
    for timestamp in timestamps:
        normalized = _timestamp(timestamp)
        if latest is None or normalized > latest:
            latest = normalized
    return SyncCursor(
        value=latest.isoformat() if latest is not None else cursor.value,
        updated_at=latest,
        metadata=dict(cursor.metadata),
    )


def _issue_updated_at(issue: Issue, fallback: datetime) -> datetime:
    return _timestamp(issue.updated_at or fallback)


def _pull_request_updated_at(pull_request: PullRequest, fallback: datetime) -> datetime:
    return _timestamp(pull_request.updated_at or fallback)


def _timestamp(value: datetime | None) -> datetime:
    timestamp = value or datetime.now(tz=UTC)
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=UTC)
    return timestamp


def _scalar_mapping(metadata: Mapping[str, JsonScalar]) -> dict[str, JsonScalar]:
    return {
        key: value
        for key, value in metadata.items()
        if value is None or isinstance(value, str | int | float | bool)
    }


def _string_metadata(metadata: Mapping[str, JsonScalar], key: str) -> str | None:
    value = metadata.get(key)
    return value if isinstance(value, str) and value else None


def _datetime_iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None
