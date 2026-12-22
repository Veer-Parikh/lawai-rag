#!/usr/bin/env bash
# Embed and index the Supreme Court corpus in rounds (about 14 h on a 4-core laptop). Safe to stop: a new run continues.
# Usage: bash scripts/embed_t3.sh [minutes per round, default 60] [GB that must stay free on C:, default 4]
set -u
cd "$(dirname "$0")/.."
minutes=${1:-60}; floor=${2:-4}; py=.venv/Scripts/python
while :; do
  report=$($py -I -m bharat_law.ingest.embed --tier t3 --max-minutes "$minutes" 2>/dev/null | tail -n 1)
  [ -n "$report" ] || { echo "embed failed"; exit 1; }
  echo "$(date '+%F %T') $report"
  free=$(df -BG --output=avail /c | tail -n 1 | tr -dc 0-9)   # Docker keeps the index on C:
  if [ "$free" -lt "$floor" ]; then
    echo "only ${free} GB free on C: vectors are kept, the index is not extended"
  else
    $py -I -m bharat_law.ingest.index 2>/dev/null | tail -n 1
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "index failed"; exit 1; }
  fi
  case $report in *'"remaining_documents": 0,'*) echo "all judgments are embedded"; exit 0 ;; esac
done
