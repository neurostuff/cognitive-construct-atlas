#!/bin/bash
# The contrast labels through the codex CLI, at a gentle pace, until every item is labelled or Codex reports a spent
# usage limit (then the run stops instead of waiting for the reset). Run where `codex login` is (the laptop):
#   scripts/label_contrasts.sh ITEMS.jsonl LABELS_DIR EFFORT [LIMIT]
# A rerun resumes. LABELS_DIR is copied to beast and to MIRROR every 30 minutes and at the end.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
ITEMS=$(realpath "$1"); OUT=$(realpath -m "$2"); EFFORT=$3; LIMIT=${4:-0}
MODEL=${MODEL:-gpt-6.1-sol}; PACE=${PACE:-20}
PY=${PY:-/home/jdkent/projects/x1-labels/venv/bin/python}           # pondie's dependencies
PONDIE=${PONDIE:-/home/jdkent/projects/x1-labels/pondie-main}      # pondie with CodexCaller (pondie #10)
export PONDIE_SCHEMA_DIR=${PONDIE_SCHEMA_DIR:-/home/jdkent/projects/neurostore/study_schema}   # pondie reads it at import
BEAST=${BEAST:-beast-proxy:/data2/james/atlas-catalog-20261128/contrast-labels/}
MIRROR=${MIRROR:-/home/jdkent/.config/Claude/side-session-notes/local_26f3d569-e909-46d7-af5a-fbee9bc1047a/contrast-labels/}
mkdir -p "$OUT" "$MIRROR"
exec 9> "$OUT/run.lock"; flock -n 9 || { echo "a run already holds $OUT/run.lock"; exit 1; }
mirror() { rsync -a --exclude run.lock "$OUT" "$BEAST"; rsync -a --exclude run.lock "$OUT" "$MIRROR"; }
LOG=$OUT/run.log; touch "$LOG"; FROM=$(stat -c %s "$LOG")
echo "$(date -Is) start: $MODEL $EFFORT, pace $PACE s, limit $LIMIT, items $ITEMS" >> "$LOG"
unset VIRTUAL_ENV
PYTHONPATH=$REPO/src:$PONDIE "$PY" -P -m construct_atlas.cli label-contrasts --items "$ITEMS" --out "$OUT" \
  --model "$MODEL" --effort "$EFFORT" --limit "$LIMIT" --pace "$PACE" >> "$LOG" 2>&1 &
P=$!; echo $P > "$OUT/run.pid"
(while sleep 1800; do mirror; done) & SYNC=$!
while kill -0 $P 2>/dev/null; do
  if tail -c +$((FROM + 1)) "$LOG" | grep -q "codex usage limit"; then
    kill $P; wait $P
    echo "$(date -Is) stopped: codex usage limit" >> "$LOG"
    break
  fi
  sleep 30
done
wait $P 2>/dev/null
pkill -P $SYNC 2>/dev/null; kill $SYNC 2>/dev/null
echo "$(date -Is) end" >> "$LOG"
rm -f "$OUT/run.pid"
mirror
