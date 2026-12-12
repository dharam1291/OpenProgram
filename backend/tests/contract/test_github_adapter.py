from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from core.domain.integrations import SyncCursor, UserRef
from infra.adapters.github.github_adapter import GitHubVcsAdapter, _build_sha


@respx.mock
async def test_github_adapter_maps_recorded_rest_payloads() -> None:
    adapter = GitHubVcsAdapter(
        base_url="https://github.test",
        token="ghp-test",
        owner="acme",
    )
    respx.get("https://github.test/orgs/acme/repos").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": 100,
                    "name": "repo",
                    "full_name": "acme/repo",
                    "default_branch": "main",
                    "private": True,
                    "archived": False,
                    "owner": {"login": "acme"},
                }
            ],
        )
    )
    respx.get("https://github.test/repos/acme/repo/commits").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "sha": "abc123",
                    "author": {"login": "asha", "id": 42},
                    "commit": {
                        "message": "Add read adapter",
                        "author": {
                            "name": "Asha",
                            "email": "asha@example.com",
                            "date": "2026-01-10T08:30:00Z",
                        },
                        "tree": {"sha": "tree123"},
                    },
                }
            ],
        )
    )
    respx.get("https://github.test/repos/acme/repo/pulls").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": 9001,
                    "number": 7,
                    "title": "Read sync",
                    "user": {"login": "asha"},
                    "state": "closed",
                    "created_at": "2026-01-10T08:45:00Z",
                    "merged_at": "2026-01-10T09:00:00Z",
                    "updated_at": "2026-01-10T09:30:00Z",
                    "draft": False,
                    "html_url": "https://github.test/acme/repo/pull/7",
                    "head": {"ref": "PO-7-read-sync"},
                    "closed_at": "2026-01-10T09:00:00Z",
                    "labels": [{"name": "type: bug"}, {"name": "backend"}],
                }
            ],
        )
    )
    respx.get("https://github.test/repos/acme/repo/issues/7/timeline").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "event": "committed",
                    "sha": "abc123",
                    "author": {"name": "Asha", "date": "2026-01-10T08:30:00Z"},
                },
                {
                    "event": "ready_for_review",
                    "actor": {"login": "asha"},
                    "created_at": "2026-01-10T08:46:00Z",
                },
                {
                    "event": "commented",
                    "actor": {"login": "noah"},
                    "created_at": "2026-01-10T08:50:00Z",
                },
                {
                    "event": "line-commented",
                    "comments": [
                        {"user": {"login": "noah"}, "created_at": "2026-01-10T08:52:00Z"},
                    ],
                },
                {
                    "event": "reviewed",
                    "state": "approved",
                    "user": {"login": "noah"},
                    "submitted_at": "2026-01-10T08:55:00Z",
                },
                {"event": "labeled", "created_at": "2026-01-10T08:56:00Z"},
            ],
        )
    )
    respx.get("https://github.test/search/issues").mock(
        return_value=httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": 9002,
                        "number": 8,
                        "title": "Follow-up",
                        "user": {"login": "asha"},
                        "state": "open",
                        "repository_url": "https://api.github.com/repos/acme/repo",
                        "updated_at": "2026-01-10T10:00:00Z",
                        "pull_request": {},
                    }
                ]
            },
        )
    )

    repos = await adapter.list_repos("demo")
    commits = await adapter.list_commits(
        "demo",
        "repo",
        SyncCursor(updated_at=datetime(2026, 1, 1, tzinfo=UTC)),
    )
    pull_requests = await adapter.list_pull_requests("demo", "repo", SyncCursor())
    authored = await adapter.list_pull_requests_for(UserRef(tenant_id="demo", external_id="asha"))

    assert repos[0].name == "acme/repo"
    assert repos[0].default_branch == "main"
    assert commits[0].sha == "abc123"
    assert commits[0].author is not None
    assert commits[0].author.external_id == "asha"
    assert pull_requests[0].id == "7"
    assert pull_requests[0].merged is True
    assert pull_requests[0].opened_at == datetime(2026, 1, 10, 8, 45, tzinfo=UTC)
    assert pull_requests[0].metadata["repo"] == "repo"
    assert pull_requests[0].metadata["source_branch"] == "PO-7-read-sync"
    assert pull_requests[0].metadata["web_url"] == "https://github.test/acme/repo/pull/7"
    assert pull_requests[0].merged_at == datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    assert pull_requests[0].closed_at == datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    assert pull_requests[0].labels == ("type: bug", "backend")
    assert [(e.kind.value, e.actor) for e in pull_requests[0].events or ()] == [
        ("commit", None),
        ("ready", "asha"),
        ("comment", "noah"),
        ("comment", "noah"),
        ("approval", "noah"),
    ]
    # A request listed for an author carries no history: it is not timed.
    assert authored[0].metadata["repo"] == "acme/repo"
    assert authored[0].events is None
    assert {call.request.method for call in respx.calls} == {"GET"}


@respx.mock
async def test_github_adapter_keeps_a_request_whose_timeline_fails() -> None:
    adapter = GitHubVcsAdapter(base_url="https://github.test", token="ghp-test", owner="acme")
    respx.get("https://github.test/repos/acme/repo/pulls").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "number": 7,
                    "title": "Read sync",
                    "user": {"login": "asha"},
                    "state": "open",
                    "created_at": "2026-01-10T08:45:00Z",
                    "updated_at": "2026-01-10T09:30:00Z",
                }
            ],
        )
    )
    respx.get("https://github.test/repos/acme/repo/issues/7/timeline").mock(
        return_value=httpx.Response(502)
    )

    pull_requests = await adapter.list_pull_requests("demo", "repo")

    assert [(pr.id, pr.events) for pr in pull_requests] == [("7", None)]


_COMMIT = "https://github.test/repos/acme/repo/commits/abc123"


@pytest.mark.parametrize(
    ("runs", "statuses", "expected"),
    [
        pytest.param([], [], None, id="no-ci"),
        pytest.param([("completed", "success"), ("completed", "skipped")], [], "success", id="ok"),
        pytest.param([("completed", "failure"), ("in_progress", None)], [], "failed", id="failed"),
        pytest.param([("completed", "success"), ("queued", None)], [], "pending", id="unfinished"),
        pytest.param([("completed", "success")], ["failure"], "failed", id="older-ci-failed"),
    ],
)
@respx.mock
async def test_github_build_folds_checks_and_statuses(
    runs: list[tuple[str, str | None]], statuses: list[str], expected: str | None
) -> None:
    adapter = GitHubVcsAdapter(base_url="https://github.test", token="ghp-test", owner="acme")
    check_runs = [{"status": state, "conclusion": conclusion} for state, conclusion in runs]
    respx.get(f"{_COMMIT}/check-runs").mock(
        return_value=httpx.Response(200, json={"check_runs": check_runs})
    )
    respx.get(f"{_COMMIT}/status").mock(
        return_value=httpx.Response(200, json={"statuses": [{"state": s} for s in statuses]})
    )

    build = await adapter.build_for_commit("demo", "repo", "abc123")

    assert (build.status if build else None) == expected


@pytest.mark.parametrize(
    ("state", "merged_at", "build_sha"),
    [
        # An open request's merge_commit_sha is only GitHub's trial merge.
        ("open", None, "head1"),
        ("closed", "2026-01-10T09:30:00Z", "merge1"),
        ("closed", None, None),
    ],
)
def test_github_build_commit_of_a_request(
    state: str, merged_at: str | None, build_sha: str | None
) -> None:
    payload = {
        "state": state,
        "merged_at": merged_at,
        "merge_commit_sha": "merge1",
        "head": {"sha": "head1"},
    }

    assert _build_sha(payload) == build_sha
