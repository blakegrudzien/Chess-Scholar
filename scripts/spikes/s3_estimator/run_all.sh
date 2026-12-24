#!/usr/bin/env bash
# Throwaway spike S3: the full scoring run, most important work first, so an
# interrupted run still leaves the core result. Every stage is resumable: rerun
# this script and finished players are skipped.
#
#   1. Rebuild the position tables for every accepted player.
#   2. 5M, every blitz player, real opponent ratings (the main result).
#   3. 5M, about 30 blitz players with the opponent fixed at 1500 (opponent test).
#   4. 5M, the rapid players.
#   5. 23M, every blitz player.
#   6. 23M, the rapid players.
#
# Usage, from the repository root, with the machine plugged in:
#   scripts/spikes/s3_estimator/run_all.sh --dry-run   # work and time per stage
#   scripts/spikes/s3_estimator/run_all.sh             # the real run
#
# caffeinate keeps macOS awake (-i idle sleep, -s system sleep on AC power).
# Closing the lid on battery still sleeps the machine.
set -euo pipefail

cd "$(dirname "$0")/../../.."
DIR=scripts/spikes/s3_estimator
LOGS=data/processed/s3_logs
mkdir -p "$LOGS"
DRY=${1:-}

if pgrep -f "$DIR/fetch.py" > /dev/null; then
  echo "fetch.py is still running; wait for it to finish first." >&2
  exit 1
fi

echo "== $(date '+%a %H:%M') rebuilding the position tables"
python "$DIR/positions.py" | tee -a "$LOGS/positions.log"

stage() {
  local name=$1
  shift
  echo
  echo "== $(date '+%a %H:%M') stage $name (log: $LOGS/$name.log)"
  if [[ "$DRY" == "--dry-run" ]]; then
    python "$DIR/score.py" "$@" --dry-run
  else
    caffeinate -is python -u "$DIR/score.py" "$@" 2>&1 | tee -a "$LOGS/$name.log"
  fi
}

stage blitz-5m --size 5m
stage blitz-5m-opp1500 --size 5m --players 30 --opponent 1500
stage rapid-5m --perf rapid --size 5m
stage blitz-23m --size 23m
stage rapid-23m --perf rapid --size 23m
echo "== $(date '+%a %H:%M') all stages done"
