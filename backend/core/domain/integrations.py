from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum

from core.domain.graph import JsonScalar


@dataclass(frozen=True, kw_only=True)
class UserRef:
    tenant_id: str
    external_id: str
    display_name: str | None = None


@dataclass(frozen=True, kw_only=True)
class SyncCursor:
    value: str | None = None
    updated_at: datetime | None = None
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class SyncCursorRecord:
    """A stored cursor with the connector and scope it belongs to."""

    connector: str
    scope: str
    cursor: SyncCursor


@dataclass(frozen=True, kw_only=True)
class Project:
    tenant_id: str
    id: str
    key: str
    name: str
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Sprint:
    tenant_id: str
    id: str
    board_id: str
    name: str
    state: str
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


class IssueState(StrEnum):
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    BLOCKED = "blocked"


@dataclass(frozen=True, kw_only=True)
class Issue:
    tenant_id: str
    key: str
    title: str
    state: IssueState
    assignee: UserRef | None = None
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)
    updated_at: datetime | None = None


class IssueChangeField(StrEnum):
    """The issue fields whose changes are kept, in provider-neutral words.

    Anything else in a tracker's history is dropped. ``SUMMARY`` and
    ``DESCRIPTION`` say only that the text changed: their values are never
    kept. Comments are not part of the history and are never read.
    """

    STATUS = "status"
    RESOLUTION = "resolution"
    ASSIGNEE = "assignee"
    DUE_DATE = "due_date"
    FIX_VERSION = "fix_version"
    LABELS = "labels"
    STORY_POINTS = "story_points"
    SPRINT = "sprint"
    ISSUE_TYPE = "issue_type"
    PARENT = "parent"
    PRIORITY = "priority"
    COMPONENTS = "components"
    SEVERITY = "severity"
    SUMMARY = "summary"
    DESCRIPTION = "description"


#: Fields whose change is kept without its values: their text is free text.
VALUELESS_CHANGE_FIELDS = frozenset({IssueChangeField.SUMMARY, IssueChangeField.DESCRIPTION})


@dataclass(frozen=True, kw_only=True)
class IssueChange:
    """One field changed on an issue: who changed it, when, from what to what.

    ``history_id`` is the tracker's id for the change set; one set may change
    several fields, and each field is one ``IssueChange``. A multi-valued
    field (fix versions, components) lists what it lost in ``from_value`` and
    what it gained in ``to_value``, comma-separated. For an assignee the values
    are tracker account ids, never names. ``author`` is None when the tracker
    names nobody (an automation or an anonymous change).
    """

    history_id: str
    author: UserRef | None
    at: datetime
    field: IssueChangeField
    from_value: str | None = None
    to_value: str | None = None


@dataclass(frozen=True, kw_only=True)
class NewIssue:
    """An issue to create in the tracker, as a person approved it. Never assigned to anyone."""

    project_key: str
    issue_type: str
    summary: str
    description: str
    labels: tuple[str, ...] = ()
    #: The tracker account of the person who approved it; None posts as the integration.
    reporter_account_id: str | None = None


class IssueCreateFailure(StrEnum):
    #: The tracker refused the integration's credentials or permissions.
    CREDENTIALS = "credentials"
    #: The tracker did not answer, or answered with a server error.
    UNREACHABLE = "unreachable"
    #: The tracker refused the issue's fields (``fields`` names them).
    REFUSED = "refused"


@dataclass(frozen=True, kw_only=True)
class IssueComment:
    id: str
    author: UserRef | None
    created_at: datetime | None
    #: Plain text: rich text flattened, mentions written as "@Name".
    body: str
    mentions: tuple[UserRef, ...] = ()


@dataclass(frozen=True, kw_only=True)
class IssueText:
    """An issue's description and comments, read on demand and never stored."""

    tenant_id: str
    key: str
    state: IssueState
    description: str
    comments: tuple[IssueComment, ...] = ()
    updated_at: datetime | None = None


class PullRequestEventKind(StrEnum):
    """What happened on a pull or merge request, in provider-neutral words."""

    #: A commit on the request, dated by when its author wrote it.
    COMMIT = "commit"
    #: Marked as a draft (GitLab "draft", GitHub "convert to draft").
    DRAFT = "draft"
    #: Marked ready for review.
    READY = "ready"
    #: A person's note or line comment.
    COMMENT = "comment"
    #: A submitted review that neither approved nor was withdrawn (GitHub).
    REVIEW = "review"
    APPROVAL = "approval"
    #: An approval taken back.
    UNAPPROVAL = "unapproval"


@dataclass(frozen=True, kw_only=True)
class PullRequestEvent:
    kind: PullRequestEventKind
    at: datetime
    #: The provider login of who did it; None for a commit.
    actor: str | None = None


@dataclass(frozen=True, kw_only=True)
class PullRequest:
    tenant_id: str
    id: str
    title: str
    author: UserRef
    merged: bool
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)
    updated_at: datetime | None = None
    opened_at: datetime | None = None
    merged_at: datetime | None = None
    closed_at: datetime | None = None
    labels: tuple[str, ...] = ()
    #: Commits, draft and ready marks, review notes and approvals, oldest first.
    #: None when the provider's history of the request was not read: a request
    #: listed for an author, or one whose history read failed.
    events: tuple[PullRequestEvent, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class Repo:
    tenant_id: str
    id: str
    name: str
    default_branch: str | None = None
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Commit:
    tenant_id: str
    repo: str
    sha: str
    message: str
    author: UserRef | None
    committed_at: datetime
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


class BuildStatus(StrEnum):
    """A build's outcome, in provider-neutral words."""

    SUCCESS = "success"
    FAILED = "failed"
    CANCELED = "canceled"
    #: Queued, running, or waiting on a person.
    PENDING = "pending"


@dataclass(frozen=True, kw_only=True)
class BuildResult:
    tenant_id: str
    id: str
    status: str
    completed_at: datetime | None = None
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class CalendarEvent:
    tenant_id: str
    user: UserRef
    starts_on: date
    ends_on: date
    kind: str
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)
