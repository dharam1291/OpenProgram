from __future__ import annotations

from typing import Protocol

from core.domain.integrations import BuildResult, Commit, PullRequest, Repo, SyncCursor, UserRef


class VcsProvider(Protocol):
    async def list_repos(self, tenant_id: str) -> list[Repo]: ...

    async def list_commits(self, tenant_id: str, repo: str, cursor: SyncCursor) -> list[Commit]: ...

    async def list_pull_requests(
        self, tenant_id: str, repo: str, cursor: SyncCursor | None = None
    ) -> list[PullRequest]: ...

    async def list_pull_requests_for(self, author: UserRef) -> list[PullRequest]: ...

    async def build_for_commit(self, tenant_id: str, repo: str, sha: str) -> BuildResult | None:
        """The commit's CI outcome, its status a ``BuildStatus``; None when no CI ran on it."""
        ...
