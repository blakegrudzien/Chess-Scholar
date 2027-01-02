"""Game report: a multi-game skill report for a Lichess player.

Runs in the Temporal worker, not in the public Streamlit app. The app imports
this package only when the REPORT_ENABLED flag is on. Design record:
docs/specs/game-report-mvp-pipeline.md.
"""
