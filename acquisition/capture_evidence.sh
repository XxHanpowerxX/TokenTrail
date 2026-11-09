#!/usr/bin/env bash
#
# capture_evidence.sh - TokenTrail Part A evidence capture
# =========================================================
# Runs a fixed set of scripted conversations through a llama.cpp server, saves
# each conversation as a slot file, and records SHA-256 hashes + ground truth
# into a dated run folder. This makes the Part A captures consistent, hashed,
# and defensible (chain of custody), and repeatable for thinking-on / thinking-off.
#
# Usage:
#   ./capture_evidence.sh <llama-server> <model.gguf> <run-label> \
#        [--thinking on|off] [--flash-attn on|off|auto] [--model-sha HEX]
#        [--max-tokens N] [--port N]
#
# --model-sha: the SHA-256 from the Hugging Face file page; the run aborts on
#              mismatch, and the verified hash is recorded in the manifest.
#
# Example (Qwen3-8B, thinking on, flash attention on):
#   ./capture_evidence.sh "$SERVER" ./models/Qwen3-8B-Q4_K_M.gguf q8b_think_on_fa_on \
#        --thinking on --flash-attn on --model-sha <hex from HF>
#
# Produces  evidence/<run-label>/ :
#   slot_01.bin ... slot_NN.bin   the captured KV/slot files (the evidence)
#   ground_truth.jsonl            per chat: prompt, response, slot file, sha256
#   manifest.json                 run metadata: model + model sha256, all hashes, times
#
# Requires: llama-server, curl, jq, sha256sum.
set -euo pipefail

LLAMA_SERVER="${1:?usage: capture_evidence.sh <llama-server> <model.gguf> <run-label> [--thinking on|off] [--flash-attn on|off|auto] [--model-sha HEX] [--max-tokens N] [--port N]}"
MODEL="${2:?need model.gguf}"
LABEL="${3:?need a run-label, e.g. q8b_think_on_fa_on}"
shift 3

THINKING="on"
FLASH_ATTN="auto"
EXPECT_SHA=""
MAX_TOKENS="1024"   # thinking-on needs room: <think> alone can exceed 256 tokens
PORT="8099"
while [ $# -gt 0 ]; do
  case "$1" in
    --thinking)   THINKING="$2";   shift 2;;
    --flash-attn) FLASH_ATTN="$2"; shift 2;;
    --model-sha)  EXPECT_SHA="$(printf '%s' "$2" | tr 'A-F' 'a-f')"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    --port)       PORT="$2";       shift 2;;
    *) echo "unknown arg: $1"; exit 1;;
  esac
done
case "$THINKING" in on) ENABLE_THINK=true;; off) ENABLE_THINK=false;; *) echo "--thinking must be on|off"; exit 1;; esac
case "$FLASH_ATTN" in on|off|auto) ;; *) echo "--flash-attn must be on|off|auto"; exit 1;; esac

for bin in curl jq sha256sum; do command -v "$bin" >/dev/null || { echo "missing: $bin"; exit 1; }; done
[ -x "$LLAMA_SERVER" ] || { echo "llama-server not executable: $LLAMA_SERVER"; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }

HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="$HERE/evidence/$LABEL"
[ -e "$RUN" ] && { echo "run folder already exists, refusing to overwrite: $RUN"; exit 1; }
mkdir -p "$RUN"
BASE="http://127.0.0.1:${PORT}"
GT="$RUN/ground_truth.jsonl"; : > "$GT"

# ---- the scripted conversations (known ground truth) --------------------------
PROMPTS=(
  "List three common Windows persistence techniques."
  "Write a PowerShell one-liner to list all scheduled tasks."
  "In two sentences, explain what a registry Run key does."
  "Explain what DLL search-order hijacking is."
)

echo "[*] model SHA-256 ..."
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
echo "    $MODEL_SHA"
if [ -n "$EXPECT_SHA" ]; then
  if [ "$MODEL_SHA" != "$EXPECT_SHA" ]; then
    echo "!! model SHA-256 does not match --model-sha ($EXPECT_SHA); aborting"
    rm -rf "$RUN"; exit 1
  fi
  echo "    matches the published hash"
else
  echo "    (no --model-sha given: compare this against the Hugging Face file page manually)"
fi

echo "[*] starting llama-server on :$PORT (thinking=$THINKING, flash-attn=$FLASH_ATTN)"
"$LLAMA_SERVER" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --slot-save-path "$RUN" --parallel 1 -c 8192 -fa "$FLASH_ATTN" > "$RUN/llama-server.log" 2>&1 &
SRV=$!
cleanup() { kill "$SRV" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 180); do
  curl -sf "$BASE/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo "server died:"; tail -n 30 "$RUN/llama-server.log"; exit 1; }
  sleep 1
done
echo "    ready"

i=0
for prompt in "${PROMPTS[@]}"; do
  i=$((i+1)); n=$(printf "%02d" "$i"); slot="slot_${n}.bin"
  echo "[*] chat $n: $prompt"
  req="$(jq -n --arg p "$prompt" --argjson think "$ENABLE_THINK" \
     --argjson max "$MAX_TOKENS" \
     '{id_slot:0, messages:[{role:"user",content:$p}], max_tokens:$max, temperature:0,
       cache_prompt:true, chat_template_kwargs:{enable_thinking:$think}}')"
  resp="$(curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$req")"
  answer="$(printf '%s' "$resp" | jq -r '.choices[0].message.content // ""')"
  reasoning="$(printf '%s' "$resp" | jq -r '.choices[0].message.reasoning_content // ""')"
  finish="$(printf '%s' "$resp" | jq -r '.choices[0].finish_reason // ""')"
  [ "$finish" = "length" ] && echo "    !! hit max_tokens ($MAX_TOKENS); response is truncated"
  # save this conversation's slot, then reset the slot for the next clean chat
  # (slot actions are POST-only; a GET is rejected)
  curl -sf "$BASE/slots/0?action=save" -H 'Content-Type: application/json' \
       -d "$(jq -n --arg f "$slot" '{filename:$f}')" >/dev/null
  curl -sf -X POST "$BASE/slots/0?action=erase" >/dev/null \
       || echo "    !! slot erase failed; next chat may share cached prefix"
  sha="$(sha256sum "$RUN/$slot" | awk '{print $1}')"
  jq -nc --arg prompt "$prompt" --arg answer "$answer" --arg reasoning "$reasoning" \
         --arg finish "$finish" --arg slot "$slot" --arg sha "$sha" --arg think "$THINKING" \
     '{chat:$slot, thinking:$think, prompt:$prompt, response:$answer,
       reasoning:$reasoning, finish_reason:$finish, sha256:$sha}' >> "$GT"
  echo "    saved $slot  sha256=$sha"
done

echo "[*] writing manifest ..."
jq -n \
  --arg tool "tokentrail-capture" --arg label "$LABEL" \
  --arg utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --arg model "$MODEL" --arg model_sha "$MODEL_SHA" \
  --arg server "$("$LLAMA_SERVER" --version 2>&1 | head -1)" \
  --arg thinking "$THINKING" --arg fa "$FLASH_ATTN" \
  --arg sha_verified "$([ -n "$EXPECT_SHA" ] && echo true || echo false)" \
  --argjson max "$MAX_TOKENS" \
  --argjson chats "$(jq -s '.' "$GT")" \
  '{tool:$tool, run_label:$label, captured_utc:$utc, llama_server:$server,
    model:$model, model_sha256:$model_sha, model_sha256_verified:($sha_verified=="true"),
    thinking:$thinking, flash_attn:$fa, max_tokens:$max,
    chat_count:($chats|length), chats:$chats}' > "$RUN/manifest.json"

echo
echo "DONE. Evidence in: $RUN"
echo "  slot files : $(ls "$RUN"/slot_*.bin | wc -l)"
echo "  ground truth: $GT"
echo "  manifest    : $RUN/manifest.json"
echo
echo "Next: copy slot_*.bin to the shared drive; commit ground_truth.jsonl + manifest.json to the repo."
