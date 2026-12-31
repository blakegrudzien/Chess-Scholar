"""Throwaway spike S4: a mock report workflow, to measure Temporal Actions per
report and the delay Temporal adds each time the workflow moves from one
stage to the next. See docs/specs/game-report-spike-plan.md, section S4.

The workflow has the planned shape of a 200-game report. Every activity only
sleeps for about as long as the real step would take, so the measurements
show Temporal's costs, not the chess work. Activities receive IDs and
durations, never game or position data, as the design requires.

    fetch                download the player's games (one at a time from Lichess)
    enrich_games         one activity per game, or per batch of games, in parallel
    quick_report         first results shown to the player
    maia_window          Maia scoring at the ratings inside the window around the
                         player's Lichess rating, split across parallel activities
    maia_expand          only in some reports: score ratings beyond an edge that
                         holds an estimate (about 18% of players at +-300)
    aggregate            final statistics; the report is complete here
    BackgroundWorkflow   a child workflow on its own task queue that scores the
                         remaining ratings for the stored data. The report does
                         not wait for it (parent close policy ABANDON)

Heartbeats are optional. They do not appear in a workflow's event history, so
their cost can only be read from the Temporal Cloud usage view, by comparing
runs with heartbeats on and off.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.workflow import ParentClosePolicy

REPORT_QUEUE = "s4-report"
BACKGROUND_QUEUE = "s4-background"

# Activities in a mock cannot fail, and a retry would change the count being
# measured, so each activity gets exactly one attempt.
ONE_ATTEMPT = RetryPolicy(maximum_attempts=1)


@dataclass
class ReportConfig:
    account: str
    games: int = 200
    enrich_batch: int = 1  # games per enrich_games activity
    maia_activities: int = 8  # parallel Maia activities (one per worker process)
    expand: bool = False  # whether this report needs a round to grow the window
    heartbeat_timeout: int = 0  # seconds; 0 means the Maia activities do not heartbeat
    scale: float = 1.0  # multiplies every duration below (small for a quick local check)
    # Durations in seconds, from the spike measurements where they exist.
    fetch_seconds: float = 10  # 200 games from the Lichess export
    enrich_seconds_per_game: float = 0.05
    quick_report_seconds: float = 1
    maia_window_seconds: float = 35  # S3 data: +-300 window, 8 processes
    maia_expand_seconds: float = 3
    aggregate_seconds: float = 1
    background_seconds: float = 70  # the ratings outside the window


@dataclass
class WorkInput:
    """What an activity receives: which report and part, and how long to work."""

    report_id: str
    part: int
    seconds: float
    heartbeat: bool = False


async def _work(params: WorkInput) -> str:
    """Sleep for the step's duration. With heartbeats on, report progress every
    second; the SDK only sends a heartbeat to the server once per throttle
    interval (a fraction of the heartbeat timeout), as it would in real code."""
    if not params.heartbeat:
        await asyncio.sleep(params.seconds)
    else:
        elapsed = 0.0
        while elapsed < params.seconds:
            step = min(1.0, params.seconds - elapsed)
            await asyncio.sleep(step)
            elapsed += step
            activity.heartbeat(elapsed)
    return f"{params.report_id}:{params.part}"


@activity.defn
async def fetch(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def enrich_games(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def quick_report(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def maia_window(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def maia_expand(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def aggregate(params: WorkInput) -> str:
    return await _work(params)


@activity.defn
async def maia_background(params: WorkInput) -> str:
    return await _work(params)


REPORT_ACTIVITIES = [fetch, enrich_games, quick_report, maia_window, maia_expand, aggregate]


def background_id(report_id: str) -> str:
    return f"{report_id}-background"


@workflow.defn
class BackgroundWorkflow:
    @workflow.run
    async def run(self, params: WorkInput) -> str:
        return await workflow.execute_activity(
            maia_background,
            params,
            task_queue=BACKGROUND_QUEUE,
            start_to_close_timeout=timedelta(seconds=params.seconds + 120),
            retry_policy=ONE_ATTEMPT,
        )


@workflow.defn
class MockReportWorkflow:
    @workflow.run
    async def run(self, cfg: ReportConfig) -> str:
        report_id = workflow.info().workflow_id

        async def step(fn, part: int, seconds: float, heartbeat: bool = False) -> str:
            seconds *= cfg.scale
            options = {}
            if heartbeat:
                options["heartbeat_timeout"] = timedelta(seconds=cfg.heartbeat_timeout)
            return await workflow.execute_activity(
                fn,
                WorkInput(report_id, part, seconds, heartbeat),
                start_to_close_timeout=timedelta(seconds=seconds + 60),
                retry_policy=ONE_ATTEMPT,
                **options,
            )

        await step(fetch, 0, cfg.fetch_seconds)

        batches = math.ceil(cfg.games / cfg.enrich_batch)
        per_batch = cfg.enrich_batch * cfg.enrich_seconds_per_game
        await asyncio.gather(*(step(enrich_games, i, per_batch) for i in range(batches)))

        await step(quick_report, 0, cfg.quick_report_seconds)

        heartbeat = cfg.heartbeat_timeout > 0
        await asyncio.gather(
            *(
                step(maia_window, i, cfg.maia_window_seconds, heartbeat)
                for i in range(cfg.maia_activities)
            )
        )
        if cfg.expand:
            await step(maia_expand, 0, cfg.maia_expand_seconds, heartbeat)

        await step(aggregate, 0, cfg.aggregate_seconds)

        # Started last and not awaited: the report is complete without it.
        await workflow.start_child_workflow(
            BackgroundWorkflow.run,
            WorkInput(report_id, 0, cfg.background_seconds * cfg.scale),
            id=background_id(report_id),
            task_queue=BACKGROUND_QUEUE,
            parent_close_policy=ParentClosePolicy.ABANDON,
        )
        return report_id


async def connect(address: str, namespace: str, api_key: str | None) -> Client:
    """Temporal Cloud with API key authentication, or the local dev server
    when no key is given."""
    if api_key is None:
        return await Client.connect(address, namespace=namespace)
    return await Client.connect(address, namespace=namespace, api_key=api_key, tls=True)
