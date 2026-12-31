"""Throwaway spike S4: start mock reports, wait for them and their background
workflows, then read each workflow's event history to count billable events
and time every stage.

Configurations (5 reports each by default; one report in every
--expand-every needs a round to grow the window):

    per-game              one enrich_games activity per game (200)
    per-5                 one enrich_games activity per 5 games (40)
    per-5-heartbeat       per-5, with heartbeats on the Maia activities

Timing comes from the timestamps Temporal records in each history:
- dispatch: scheduled to started, how long an activity waits to be picked up
- gap: one stage's last completion to the next stage's first scheduling, how
  long the workflow takes to react and move on (one round trip)
- overhead: a stage's elapsed time minus the time its activities slept

Action counts from the history are an estimate (one each for the workflow
start, every scheduled activity and the child workflow start). Heartbeats are
not in the history: read the Temporal Cloud usage view before and after a run
to get the billed total.

    python scripts/spikes/s4_temporal/run.py --config per-5 --local --scale 0.05
    python scripts/spikes/s4_temporal/run.py --config per-game
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from shared import REPORT_QUEUE, MockReportWorkflow, ReportConfig, background_id, connect
from temporalio.api.enums.v1 import EventType

CONFIGS = {
    "per-game": {"enrich_batch": 1},
    "per-5": {"enrich_batch": 5},
    "per-5-heartbeat": {"enrich_batch": 5, "heartbeat_timeout": 10},
}
STAGES = ["fetch", "enrich_games", "quick_report", "maia_window", "maia_expand", "aggregate"]
BILLABLE = {
    "EVENT_TYPE_WORKFLOW_EXECUTION_STARTED",
    "EVENT_TYPE_ACTIVITY_TASK_SCHEDULED",
    "EVENT_TYPE_START_CHILD_WORKFLOW_EXECUTION_INITIATED",
}
OUT = Path(__file__).resolve().parents[3] / "data" / "processed" / "s4"


def seconds(ts) -> float:
    return ts.seconds + ts.nanos / 1e9


async def read_history(client, workflow_id: str) -> tuple[Counter, dict]:
    """Event counts by type, and per activity type: scheduled, started and
    completed times."""
    history = await client.get_workflow_handle(workflow_id).fetch_history()
    counts, scheduled, started, completed = Counter(), {}, {}, {}
    begin = seconds(history.events[0].event_time)  # the workflow-started event
    for event in history.events:
        kind = EventType.Name(event.event_type)
        counts[kind] += 1
        at = seconds(event.event_time)
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED:
            name = event.activity_task_scheduled_event_attributes.activity_type.name
            scheduled[event.event_id] = (name, at)
        elif event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_STARTED:
            started[event.activity_task_started_event_attributes.scheduled_event_id] = at
        elif event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_COMPLETED:
            completed[event.activity_task_completed_event_attributes.scheduled_event_id] = at
    stages: dict[str, dict] = {}
    for event_id, (name, at) in scheduled.items():
        stage = stages.setdefault(name, {"scheduled": [], "started": [], "completed": []})
        stage["scheduled"].append(at - begin)
        stage["started"].append(started[event_id] - begin)
        stage["completed"].append(completed[event_id] - begin)
    return counts, stages


def summarize_report(cfg: ReportConfig, counts: Counter, bg_counts: Counter, stages: dict) -> dict:
    sleep = {
        "fetch": cfg.fetch_seconds,
        "enrich_games": cfg.enrich_batch * cfg.enrich_seconds_per_game,
        "quick_report": cfg.quick_report_seconds,
        "maia_window": cfg.maia_window_seconds,
        "maia_expand": cfg.maia_expand_seconds,
        "aggregate": cfg.aggregate_seconds,
    }
    found = {
        "expand": cfg.expand,
        "actions_report": sum(v for k, v in counts.items() if k in BILLABLE),
        "actions_background": sum(v for k, v in bg_counts.items() if k in BILLABLE),
        "events": dict(counts),
        "stages": {},
    }
    previous_end = None
    for name in STAGES:
        if name not in stages:
            continue
        s = stages[name]
        first, last = min(s["scheduled"]), max(s["completed"])
        dispatch = [b - a for a, b in zip(s["scheduled"], s["started"], strict=True)]
        found["stages"][name] = {
            "activities": len(s["scheduled"]),
            "elapsed": round(last - first, 3),
            "overhead": round(last - first - sleep[name] * cfg.scale, 3),
            "dispatch_median": round(statistics.median(dispatch), 3),
            "gap_before": None if previous_end is None else round(first - previous_end, 3),
        }
        previous_end = last
    found["to_quick_report"] = round(max(stages["quick_report"]["completed"]), 3)
    found["to_complete"] = round(max(stages["aggregate"]["completed"]), 3)
    return found


def print_summary(name: str, reports: list[dict], scale: float) -> None:
    print(f"\n{name}: {len(reports)} reports (durations x{scale})")
    actions = [r["actions_report"] + r["actions_background"] for r in reports]
    print(f"  estimated Actions per report (history): {actions}  (heartbeats not included)")
    for key, label in (("to_quick_report", "to quick report"), ("to_complete", "to complete")):
        print(f"  {label:16} median {statistics.median(r[key] for r in reports):.2f} s")
    widths = {"activities": 11, "elapsed": 9, "overhead": 10, "dispatch": 10, "gap before": 12}
    print(f"  {'stage':14}" + "".join(f"{h:>{w}}" for h, w in widths.items()))
    for stage in STAGES:
        rows = [r["stages"][stage] for r in reports if stage in r["stages"]]
        if not rows:
            continue
        gaps = [r["gap_before"] for r in rows if r["gap_before"] is not None]
        gap = f"{statistics.median(gaps):12.3f}" if gaps else f"{'':12}"
        print(
            f"  {stage:14}{rows[0]['activities']:>11}"
            f"{statistics.median(r['elapsed'] for r in rows):9.2f}"
            f"{statistics.median(r['overhead'] for r in rows):10.3f}"
            f"{statistics.median(r['dispatch_median'] for r in rows):10.3f}{gap}"
        )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--reports", type=int, default=5)
    parser.add_argument("--expand-every", type=int, default=5, help="one report in N expands")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every duration")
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

    stamp = time.strftime("%Y%m%d-%H%M%S")
    configs, handles = {}, []
    for i in range(args.reports):
        workflow_id = f"s4-{args.config}-{i}-{stamp}"
        cfg = ReportConfig(
            account=f"mock-player-{i}",
            expand=i % args.expand_every == 0,
            scale=args.scale,
            **CONFIGS[args.config],
        )
        configs[workflow_id] = cfg
        handles.append(
            await client.start_workflow(
                MockReportWorkflow.run, cfg, id=workflow_id, task_queue=REPORT_QUEUE
            )
        )
    print(f"{time.strftime('%H:%M:%S')} started {len(handles)} reports ({args.config})", flush=True)
    await asyncio.gather(*(h.result() for h in handles))
    print(f"{time.strftime('%H:%M:%S')} reports complete; waiting for background", flush=True)
    await asyncio.gather(
        *(client.get_workflow_handle(background_id(h.id)).result() for h in handles)
    )
    print(f"{time.strftime('%H:%M:%S')} background complete", flush=True)

    reports = []
    for h in handles:
        counts, stages = await read_history(client, h.id)
        bg_counts, _ = await read_history(client, background_id(h.id))
        reports.append(
            {"workflow_id": h.id} | summarize_report(configs[h.id], counts, bg_counts, stages)
        )
    print_summary(args.config, reports, args.scale)

    OUT.mkdir(parents=True, exist_ok=True)
    target = "local" if args.local else "cloud"
    path = OUT / f"{args.config}-{target}-{stamp}.json"
    path.write_text(
        json.dumps({"config": args.config, "scale": args.scale, "reports": reports}, indent=1)
    )
    print(f"\nwrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
