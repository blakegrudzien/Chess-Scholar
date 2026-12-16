"""Throwaway spike S1: the workflow, activity and connection settings shared by
the Streamlit page (which starts and queries the workflow) and the laptop
worker (which runs it).

The question this spike answers: can a page on Streamlit Community Cloud start
a Temporal Cloud workflow, have a worker on a laptop run it, and then read its
status back? See docs/specs/game-report-spike-plan.md, section S1.

Design notes:
- The print happens in the activity, not the workflow. Temporal rebuilds a
  workflow's state by re-running its code against the recorded event history
  (replay), so a print in workflow code would run again on every replay.
  Activities are not re-run on replay; their recorded result is reused.
- The counter lives in the workflow. It is plain state, not a side effect, so
  replay rebuilds it to the same value. A query handler exposes it to the page.
- The activity waits after printing so the page has time to query the
  workflow while it is still running, not only after it completes.
"""

import asyncio
from dataclasses import dataclass
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.client import Client

# The page and the worker must agree on this name exactly. A mismatch is one
# of the failure modes S1 checks for: the workflow starts but no worker is
# polling its queue, so it never progresses.
TASK_QUEUE = "s1-spike"


@dataclass
class S1Input:
    message: str
    wait_seconds: int = 15


@activity.defn
async def log_message(params: S1Input) -> str:
    print(f"[S1 activity] {params.message}", flush=True)
    await asyncio.sleep(params.wait_seconds)
    return f"logged: {params.message}"


@workflow.defn
class S1Workflow:
    def __init__(self) -> None:
        self._count = 0

    @workflow.run
    async def run(self, params: S1Input) -> str:
        result = await workflow.execute_activity(
            log_message,
            params,
            start_to_close_timeout=timedelta(seconds=params.wait_seconds + 30),
        )
        self._count += 1
        return result

    @workflow.query
    def count(self) -> int:
        return self._count


async def connect(address: str, namespace: str, api_key: str) -> Client:
    """Connect to Temporal Cloud with API key authentication (TLS required)."""
    return await Client.connect(address, namespace=namespace, api_key=api_key, tls=True)
