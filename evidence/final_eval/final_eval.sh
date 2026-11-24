#!/usr/bin/env bash
# Final evaluation: TokenTrail at one commit over the whole Part A evidence set.
set -u
cd "$(git rev-parse --show-toplevel)"
PY=${PY:-poc/.venv/Scripts/python.exe}
EV=${EV:?set EV to the drive_upload folder}
WORK=${WORK:-./final_eval_work}
MODEL=$EV/model/Qwen3-8B-Q4_K_M.gguf
export OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
mkdir -p "$WORK/cases" "$WORK/logs"
LOG=$WORK/logs/run.log
echo "commit $(git rev-parse HEAD) start $(date -Iseconds)" | tee -a "$LOG"
echo "pytsk3 $($PY -c "import pytsk3;print(pytsk3.TSK_VERSION_STR)")" | tee -a "$LOG"

step() {  # case, ingest args...
  local case=$1; shift
  local t0=$(date +%s)
  echo "== $case ingest $* ($(date +%T))" | tee -a "$LOG"
  $PY -m tokentrail ingest "$@" --case "$WORK/cases/$case" >> "$WORK/logs/$case.log" 2>&1 || echo "   ingest FAILED" | tee -a "$LOG"
  echo "   ingest $(( $(date +%s) - t0 ))s" | tee -a "$LOG"
}
report() {
  local case=$1 t0=$(date +%s)
  $PY -m tokentrail report --case "$WORK/cases/$case" >> "$WORK/logs/$case.log" 2>&1 || echo "   report FAILED" | tee -a "$LOG"
  echo "   report $case $(( $(date +%s) - t0 ))s" | tee -a "$LOG"
}
recover() {
  local case=$1 t0=$(date +%s)
  $PY -m tokentrail recover --case "$WORK/cases/$case" --model "$MODEL" >> "$WORK/logs/$case.log" 2>&1 || echo "   recover FAILED" | tee -a "$LOG"
  echo "   recover $case $(( $(date +%s) - t0 ))s" | tee -a "$LOG"
  report "$case"
}

for cap in q8b_think_off_fa_on q8b_think_on_fa_on; do
  for f in "$EV"/slots/$cap/*.bin; do step "slots__$cap" "$f"; done
  recover "slots__$cap"
done
step disk_images__q8b_deleted "$EV/disk_images/q8b_deleted/disk.img" --image
recover disk_images__q8b_deleted
for d in ollama_dumps/ollama_q8b_think_off ollama_dumps/ollama_q8b_think_on \
         lmstudio_dumps/lmstudio_q8b_think_off lmstudio_dumps/lmstudio_q8b_think_on; do
  c=${d//\//__}
  step "$c" "$EV/$d/runner.dmp" --memory
  recover "$c"
done
step ram_image_ollama_vm "$EV/ram_image_ollama_vm/ram.raw" --memory
recover ram_image_ollama_vm

echo "== scoring ($(date +%T))" | tee -a "$LOG"
$PY -m experiments.comparison.run "$EV" "$WORK" tokentrail >> "$LOG" 2>&1
cp experiments/comparison/results/results.csv "$WORK/results_all_tools.csv"
echo "done $(date -Iseconds)" | tee -a "$LOG"
