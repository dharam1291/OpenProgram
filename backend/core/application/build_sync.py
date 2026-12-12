"""The CI build of each recent merge request, kept as its own ``ci_build`` facts.

A merge request's fact names the commit to ask about (``build_sha``): the one it
left on its target branch once merged, its head while open. A build finishes, or
is run again, without the request being updated, so every sync asks again until
the build passes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta

from core.application.merge_request_links import (
    MERGE_REQUEST_FACT_SOURCE,
    is_merged_merge_request,
)
from core.domain.errors import ProviderUnavailable
from core.domain.graph import EntityRef, FactEvent
from core.domain.integrations import BuildResult, BuildStatus
from core.ports.repositories import TimeSeriesRepository
from core.ports.vcs import VcsProvider

BUILD_FACT_SOURCE = "ci_build"
#: A request not updated for this long is no longer asked about.
_BUILD_WINDOW = timedelta(days=3)
_FACT_LIMIT = 2000
_READ_CONCURRENCY = 4


async def sync_builds(
    vcs_provider: VcsProvider,
    time_series_repository: TimeSeriesRepository,
    repo: str,
    repo_ref: EntityRef,
    now: datetime,
) -> None:
    """Record the build of each recent merge request in the repository, when it changed."""
    tenant_id = repo_ref.tenant_id
    facts = await time_series_repository.list_recent_facts(
        tenant_id,
        since=now - _BUILD_WINDOW,
        sources=(MERGE_REQUEST_FACT_SOURCE, BUILD_FACT_SOURCE),
        limit=_FACT_LIMIT,
    )
    builds = latest_builds(facts)
    requests = {
        sha: fact
        for fact in _latest_requests(facts, repo)
        if isinstance(sha := fact.payload.get("build_sha"), str)
        and _status(builds.get((repo, sha))) != BuildStatus.SUCCESS
    }
    limit = asyncio.Semaphore(_READ_CONCURRENCY)

    async def read(sha: str) -> BuildResult | None:
        async with limit:
            try:
                return await vcs_provider.build_for_commit(tenant_id, repo, sha)
            except ProviderUnavailable:
                # The requests are synced already; the next sync asks again.
                return None

    results = await asyncio.gather(*(read(sha) for sha in requests))
    for (sha, request), build in zip(requests.items(), results, strict=True):
        if build is None or build.status == _status(builds.get((repo, sha))):
            continue
        merged = is_merged_merge_request(request)
        await time_series_repository.append_fact_once(
            FactEvent(
                tenant_id=tenant_id,
                source=BUILD_FACT_SOURCE,
                entity_ref=repo_ref,
                payload={
                    "repo": repo,
                    "sha": sha,
                    "status": build.status,
                    "web_url": build.metadata.get("web_url"),
                    "merged_into": request.payload.get("target_branch") if merged else None,
                    "merged_at": request.payload.get("merged_at") if merged else None,
                },
                observed_at=now,
                correlation_id=f"ci:build:{tenant_id}:{repo}:{sha}:{now.isoformat()}",
            )
        )


def latest_builds(facts: Iterable[FactEvent]) -> dict[tuple[str, str], FactEvent]:
    """The latest build fact of each commit, by ``(repo, sha)``."""
    return {
        (str(fact.payload.get("repo")), str(fact.payload.get("sha"))): fact
        for fact in _oldest_first(facts)
        if fact.source == BUILD_FACT_SOURCE
    }


def failing_builds(facts: Iterable[FactEvent]) -> dict[tuple[str, str], FactEvent]:
    """The builds that failed and still matter, by ``(repo, sha)``.

    A commit that broke a branch stays red for good. It stops counting once a
    later merge into the same branch builds green.
    """
    builds = latest_builds(facts)
    last_green: dict[tuple[object, object], datetime] = {}
    for fact in builds.values():
        merged_at = _merged_at(fact)
        if merged_at is not None and _status(fact) == BuildStatus.SUCCESS:
            branch = _branch(fact)
            last_green[branch] = max(merged_at, last_green.get(branch, merged_at))
    failing: dict[tuple[str, str], FactEvent] = {}
    for commit, fact in builds.items():
        if _status(fact) != BuildStatus.FAILED:
            continue
        merged_at, green_at = _merged_at(fact), last_green.get(_branch(fact))
        if merged_at is None or green_at is None or green_at <= merged_at:
            failing[commit] = fact
    return failing


def _latest_requests(facts: Iterable[FactEvent], repo: str) -> list[FactEvent]:
    latest: Mapping[object, FactEvent] = {
        fact.payload.get("id"): fact
        for fact in _oldest_first(facts)
        if fact.source == MERGE_REQUEST_FACT_SOURCE and fact.payload.get("repo") == repo
    }
    return list(latest.values())


def _oldest_first(facts: Iterable[FactEvent]) -> list[FactEvent]:
    return sorted(facts, key=lambda fact: (fact.observed_at, fact.ingested_at))


def _status(build: FactEvent | None) -> object:
    return build.payload.get("status") if build is not None else None


def _branch(build: FactEvent) -> tuple[object, object]:
    return build.payload.get("repo"), build.payload.get("merged_into")


def _merged_at(build: FactEvent) -> datetime | None:
    value = build.payload.get("merged_at")
    return datetime.fromisoformat(value) if isinstance(value, str) else None
