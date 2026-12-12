"""A merge request's build, from the code host to the "done, but red" finding."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from core.application.blocker_resolution import BlockerResolutionService
from core.application.build_sync import BUILD_FACT_SOURCE
from core.application.risk_service import RiskService
from core.application.sync_services import VcsReadSyncService
from core.domain.errors import ProviderUnavailable
from core.domain.graph import Developer, EdgeKind, GraphEdge, Project, Task
from core.domain.integrations import BuildResult, PullRequest, Repo, UserRef
from core.domain.risk import DriftFinding, DriftFindingKind
from infra.persistence.in_memory_graph import InMemoryGraphStore
from tests.contract.fakes import FakeVcsProvider

TENANT = "demo"
REPO = "acme/api"
NOW = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)


def _request(
    pr_id: str, title: str, *, merged: bool = True, hours_ago: int = 2, into: str = "main"
) -> PullRequest:
    at = NOW - timedelta(hours=hours_ago)
    return PullRequest(
        tenant_id=TENANT,
        id=pr_id,
        title=title,
        author=UserRef(tenant_id=TENANT, external_id="U-liam"),
        merged=merged,
        merged_at=at if merged else None,
        updated_at=at,
        metadata={"repo": REPO, "target_branch": into, "build_sha": f"sha-{pr_id}"},
    )


class _Console:
    """A project with one issue, synced and checked as the app does it."""

    def __init__(self, *requests: PullRequest, builds: dict[str, str]) -> None:
        self.store = InMemoryGraphStore()
        self.vcs = FakeVcsProvider(
            repos=[Repo(tenant_id=TENANT, id="r-1", name=REPO, default_branch="main")],
            pull_requests=list(requests),
            builds=builds,
        )

    async def seed(self, issue_state: str = "done") -> None:
        await self.store.upsert_node(
            Project(tenant_id=TENANT, id="proj-1", name="P", metadata={"github_repos": REPO})
        )
        await self.store.upsert_node(Developer(tenant_id=TENANT, id="U-liam", name="Liam"))
        await self.store.upsert_node(
            Task(
                tenant_id=TENANT,
                id="CHK-3",
                name="Payments",
                metadata={"key": "CHK-3", "state": issue_state},
            )
        )
        for source, kind in (("proj-1", EdgeKind.CONTAINS), ("U-liam", EdgeKind.ASSIGNED_TO)):
            await self.store.add_edge(
                GraphEdge(tenant_id=TENANT, from_node_id=source, to_node_id="CHK-3", kind=kind)
            )

    async def sync(self, at: datetime = NOW) -> None:
        await VcsReadSyncService(
            vcs_provider=self.vcs,
            graph_repository=self.store,
            time_series_repository=self.store,
            cursor_repository=self.store,
        ).sync_repo(tenant_id=TENANT, repo_name=REPO, observed_at=at)

    async def findings(self) -> list[DriftFinding]:
        service = RiskService(
            graph_repository=self.store,
            time_series_repository=self.store,
            status_repository=self.store,
            blocker_resolution=BlockerResolutionService(self.store, self.store),
            rollup_repository=self.store,
        )
        return [
            finding
            for finding in await service.project_drift(TENANT, "proj-1", NOW.date())
            if finding.kind is DriftFindingKind.DONE_WITH_FAILING_BUILD
        ]


async def test_a_done_issue_is_flagged_when_main_fails_after_its_merge() -> None:
    console = _Console(_request("1", "CHK-3 pay"), builds={"sha-1": "failed"})
    await console.seed()
    await console.sync()

    (finding,) = await console.findings()

    assert finding.reason == "CHK-3 is done, but the build on main failed after its merge."
    assert finding.owner_id == "U-liam"
    assert finding.evidence is not None
    assert finding.evidence.identifier == "acme/api#1"
    assert finding.evidence.url == "https://ci.test/sha-1"


async def test_a_done_issue_is_flagged_when_its_open_request_fails() -> None:
    console = _Console(_request("1", "CHK-3 pay", merged=False), builds={"sha-1": "failed"})
    await console.seed()
    await console.sync()

    assert [finding.reason for finding in await console.findings()] == [
        "CHK-3 is done, but its open merge request fails to build."
    ]


@pytest.mark.parametrize(
    ("issue_state", "build"),
    [("done", "success"), ("done", "pending"), ("done", "canceled"), ("in_progress", "failed")],
)
async def test_nothing_is_flagged_unless_the_issue_is_done_and_the_build_failed(
    issue_state: str, build: str
) -> None:
    console = _Console(_request("1", "CHK-3 pay"), builds={"sha-1": build})
    await console.seed(issue_state)
    await console.sync()

    assert await console.findings() == []


@pytest.mark.parametrize(
    ("other", "build", "flagged"),
    [
        pytest.param(_request("2", "fix", hours_ago=1), "success", False, id="later-and-green"),
        pytest.param(_request("2", "more", hours_ago=1), "failed", True, id="later-and-red"),
        pytest.param(_request("2", "before", hours_ago=5), "success", True, id="earlier"),
        pytest.param(
            _request("2", "x", hours_ago=1, into="release"), "success", True, id="other-branch"
        ),
    ],
)
async def test_a_later_green_merge_into_the_branch_clears_it(
    other: PullRequest, build: str, flagged: bool
) -> None:
    console = _Console(
        _request("1", "CHK-3 pay"), other, builds={"sha-1": "failed", "sha-2": build}
    )
    await console.seed()
    await console.sync()

    assert bool(await console.findings()) is flagged


async def test_a_build_is_asked_again_until_it_passes() -> None:
    # The request itself is not updated when its build starts, fails or is run again.
    console = _Console(_request("1", "CHK-3 pay"), builds={})
    await console.seed()
    await console.sync()
    assert await console.findings() == []

    console.vcs.builds["sha-1"] = "failed"
    await console.sync(NOW + timedelta(minutes=15))
    assert len(await console.findings()) == 1

    console.vcs.builds["sha-1"] = "success"
    await console.sync(NOW + timedelta(minutes=30))
    assert await console.findings() == []

    console.vcs.builds["sha-1"] = "failed"
    await console.sync(NOW + timedelta(minutes=45))
    facts = await console.store.list_recent_facts(TENANT, sources=(BUILD_FACT_SOURCE,))
    assert [fact.payload["status"] for fact in facts] == ["success", "failed"]


async def test_an_unreadable_build_does_not_fail_the_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    console = _Console(_request("1", "CHK-3 pay"), builds={})

    async def unreachable(tenant_id: str, repo: str, sha: str) -> BuildResult | None:
        raise ProviderUnavailable("CI request failed")

    monkeypatch.setattr(console.vcs, "build_for_commit", unreachable)
    await console.seed()
    await console.sync()

    assert await console.findings() == []
