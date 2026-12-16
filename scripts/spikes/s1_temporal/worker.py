"""Throwaway spike S1: the worker that runs on the laptop.

It opens an outbound connection to Temporal Cloud and long-polls the S1 task
queue, so it needs no open ports or public address.

Run from the repo root, with TEMPORAL_ADDRESS, TEMPORAL_NAMESPACE and
TEMPORAL_API_KEY set in .env:

    python scripts/spikes/s1_temporal/worker.py

Stop it with Ctrl+C.
"""

import asyncio
import os

from dotenv import load_dotenv
from shared import TASK_QUEUE, S1Workflow, connect, log_message
from temporalio.worker import Worker


async def main() -> None:
    load_dotenv()
    client = await connect(
        os.environ["TEMPORAL_ADDRESS"],
        os.environ["TEMPORAL_NAMESPACE"],
        os.environ["TEMPORAL_API_KEY"],
    )
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[S1Workflow],
        activities=[log_message],
    )
    print(f"[S1 worker] connected, polling task queue '{TASK_QUEUE}'", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
