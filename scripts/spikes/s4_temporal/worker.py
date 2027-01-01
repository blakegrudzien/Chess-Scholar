"""Throwaway spike S4: the laptop worker for the mock report workflow.

Polls two task queues: the report queue (workflow and report activities) and
the background queue, which runs one background activity at a time so it only
takes spare capacity, as the production background pass would.

Run from the repo root, with TEMPORAL_ADDRESS, TEMPORAL_NAMESPACE and
TEMPORAL_API_KEY in .env:

    python scripts/spikes/s4_temporal/worker.py
    python scripts/spikes/s4_temporal/worker.py --local   # temporal server start-dev

Stop it with Ctrl+C.
"""

import argparse
import asyncio
import os

from dotenv import load_dotenv
from shared import (
    BACKGROUND_QUEUE,
    REPORT_ACTIVITIES,
    REPORT_QUEUE,
    BackgroundWorkflow,
    MockReportWorkflow,
    connect,
    maia_background,
)
from temporalio.worker import Worker


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="use the local dev server")
    args = parser.parse_args()
    load_dotenv()
    if args.local:
        client = await connect("localhost:7233", "default", None)
    else:
        client = await connect(
            os.environ["TEMPORAL_ADDRESS"],
            os.environ["TEMPORAL_NAMESPACE"],
            os.environ["TEMPORAL_API_KEY"],
        )
    report = Worker(
        client,
        task_queue=REPORT_QUEUE,
        workflows=[MockReportWorkflow],
        activities=REPORT_ACTIVITIES,
        # Mock activities only sleep, so a whole report's 200 enrich activities
        # can run at once without loading the laptop.
        max_concurrent_activities=500,
    )
    background = Worker(
        client,
        task_queue=BACKGROUND_QUEUE,
        workflows=[BackgroundWorkflow],
        activities=[maia_background],
        max_concurrent_activities=1,
    )
    print(f"[S4 worker] polling '{REPORT_QUEUE}' and '{BACKGROUND_QUEUE}'", flush=True)
    await asyncio.gather(report.run(), background.run())


if __name__ == "__main__":
    asyncio.run(main())
