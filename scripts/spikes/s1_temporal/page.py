"""Throwaway spike S1: the Streamlit page, deployed as its own private app on
Streamlit Community Cloud with this file as the entrypoint. It is separate
from the public Chess Scholar app and shares none of its dependencies or
secrets.

Secrets (Streamlit app settings): TEMPORAL_ADDRESS, TEMPORAL_NAMESPACE,
TEMPORAL_API_KEY.

The page shows two kinds of status on purpose:
- describe: answered by Temporal Cloud from the event history alone, so it
  works even when the laptop worker is offline.
- query: answered by a worker replaying the workflow, so it fails when the
  worker is offline. Errors are shown, not hidden, since a failed query is
  one of the outcomes this spike needs to see.
"""

import asyncio
import time
import uuid

import streamlit as st
from shared import TASK_QUEUE, S1Input, S1Workflow, connect


async def _client():
    return await connect(
        st.secrets["TEMPORAL_ADDRESS"],
        st.secrets["TEMPORAL_NAMESPACE"],
        st.secrets["TEMPORAL_API_KEY"],
    )


async def _start() -> str:
    client = await _client()
    workflow_id = f"s1-{uuid.uuid4().hex[:8]}"
    await client.start_workflow(
        S1Workflow.run,
        S1Input(message=f"started from Streamlit at {time.strftime('%H:%M:%S %Z')}"),
        id=workflow_id,
        task_queue=TASK_QUEUE,
    )
    return workflow_id


async def _status(workflow_id: str) -> dict:
    client = await _client()
    handle = client.get_workflow_handle(workflow_id)
    description = await handle.describe()
    result = {"describe_status": description.status.name if description.status else "UNKNOWN"}
    try:
        result["query_count"] = await handle.query(S1Workflow.count)
    except Exception as exc:  # noqa: BLE001 -- the spike reports any query failure as-is
        result["query_error"] = f"{type(exc).__name__}: {exc}"
    return result


st.title("S1: Streamlit Cloud to Temporal Cloud")

if st.button("Start workflow"):
    try:
        st.session_state["workflow_id"] = asyncio.run(_start())
    except Exception as exc:  # noqa: BLE001
        st.error(f"Start failed: {type(exc).__name__}: {exc}")

workflow_id = st.session_state.get("workflow_id")
if workflow_id:
    st.write(f"Workflow ID: `{workflow_id}`")
    if st.button("Check status"):
        try:
            st.json(asyncio.run(_status(workflow_id)))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Describe failed: {type(exc).__name__}: {exc}")
