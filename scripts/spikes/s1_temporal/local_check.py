"""Throwaway spike S1: run the same workflow against Temporal's local dev
server, with the worker in-process, before involving Temporal Cloud.

If this passes and the Cloud run fails, the problem is the connection or
credentials, not the workflow code. The SDK downloads the dev server binary
on first use.

    python scripts/spikes/s1_temporal/local_check.py
"""

import asyncio
import uuid

from shared import TASK_QUEUE, S1Input, S1Workflow, log_message
from temporalio.client import WorkflowExecutionStatus
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


async def main() -> None:
    async with await WorkflowEnvironment.start_local() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[S1Workflow],
            activities=[log_message],
        ):
            handle = await env.client.start_workflow(
                S1Workflow.run,
                S1Input(message="local check", wait_seconds=3),
                id=f"s1-local-{uuid.uuid4().hex[:8]}",
                task_queue=TASK_QUEUE,
            )

            await asyncio.sleep(1)
            mid_status = (await handle.describe()).status
            mid_count = await handle.query(S1Workflow.count)
            print(f"mid-run:   describe={mid_status and mid_status.name}, query count={mid_count}")

            result = await handle.result()
            end_status = (await handle.describe()).status
            end_count = await handle.query(S1Workflow.count)
            print(f"completed: describe={end_status and end_status.name}, query count={end_count}")
            print(f"result:    {result}")

            passed = (
                mid_status == WorkflowExecutionStatus.RUNNING
                and mid_count == 0
                and end_status == WorkflowExecutionStatus.COMPLETED
                and end_count == 1
            )
            print("LOCAL CHECK PASSED" if passed else "LOCAL CHECK FAILED")
            if not passed:
                raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
