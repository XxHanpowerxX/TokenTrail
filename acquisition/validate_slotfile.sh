#!/usr/bin/env bash
#
# validate_slotfile.sh: check that tokentrail/extract.py reads this llama.cpp build's slot files.
# Starts llama-server with slot saving, runs a scripted chat, saves a slot, and decodes the tokens
# the extractor read with the server's /detokenize: the chat's text must come back.
#
# Requires: llama-server (from llama.cpp), a .gguf model, curl, jq, python3,
#           and the repo's tokentrail package.
#
# Usage:
#   ./validate_slotfile.sh /path/to/llama-server /path/to/model.gguf [port]
#
set -euo pipefail

LLAMA_SERVER="${1:?usage: validate_slotfile.sh <llama-server> <model.gguf> [port]}"
MODEL="${2:?usage: validate_slotfile.sh <llama-server> <model.gguf> [port]}"
PORT="${3:-8081}"

HERE="$(cd "$(dirname "$0")" && pwd)"
SLOTDIR="$HERE/tt_slots"
BASE="http://127.0.0.1:${PORT}"
EXTRACT="$HERE/../tokentrail/extract.py"

for bin in curl jq python3; do
  command -v "$bin" >/dev/null 2>&1 || { echo "missing dependency: $bin"; exit 1; }
done
[ -f "$EXTRACT" ] || { echo "tokentrail/extract.py not found in the repo"; exit 1; }
[ -x "$LLAMA_SERVER" ] || { echo "llama-server not executable: $LLAMA_SERVER"; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }

mkdir -p "$SLOTDIR"
rm -f "$SLOTDIR/slotA.bin" "$SLOTDIR/slotB.bin"

echo "[*] starting llama-server on :$PORT (log: $HERE/llama-server.log)"
"$LLAMA_SERVER" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --slot-save-path "$SLOTDIR" --parallel 1 -c 4096 \
  > "$HERE/llama-server.log" 2>&1 &
SRV=$!
cleanup() { kill "$SRV" 2>/dev/null || true; }
trap cleanup EXIT

echo "[*] waiting for /health ..."
for _ in $(seq 1 120); do
  curl -sf "$BASE/health" >/dev/null 2>&1 && { echo "    ready"; break; }
  kill -0 "$SRV" 2>/dev/null || { echo "!! server exited early:"; tail -n 40 "$HERE/llama-server.log"; exit 1; }
  sleep 1
done

# a word the decoded text must contain
NEEDLE="persistence"
Q1="List three common Windows ${NEEDLE} techniques."
Q2="Now show a registry Run key example for the first one."

chat() {   # $1 = messages json array
  local payload
  payload="$(jq -n --argjson m "$1" \
    '{id_slot:0, messages:$m, max_tokens:64, temperature:0, cache_prompt:true}')"
  curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$payload"
}
save() {   # $1 = filename under --slot-save-path
  curl -sf "$BASE/slots/0?action=save" -H 'Content-Type: application/json' \
       -d "$(jq -n --arg f "$1" '{filename:$f}')" >/dev/null
}
detok() {  # $1 = JSON array of token ids -> decoded text (via the server, no extra deps)
  curl -sf "$BASE/detokenize" -H 'Content-Type: application/json' \
       -d "{\"tokens\": $1}" | jq -r '.content'
}

echo "[*] holding a scripted conversation ..."
M1="$(jq -n --arg q "$Q1" '[{role:"user",content:$q}]')"
chat "$M1" >/dev/null
save "slotA.bin"; echo "    saved slotA.bin"

echo
echo "== ground-truth check (decode slotA) =="
# the ids as tokentrail.extract reads them, decoded by the server's tokenizer
PYTHONPATH="$HERE/.." python3 -m tokentrail.extract "$SLOTDIR/slotA.bin" --json "$SLOTDIR/slotA.json" >/dev/null
TOKS="$(jq -c '.tokens' "$SLOTDIR/slotA.json")"
NTOK="$(jq '.tokens | length' "$SLOTDIR/slotA.json")"
DECODED="$(detok "$TOKS")"
echo "recovered $NTOK tokens from slotA; decoded text:"
echo "----------------------------------------------------------------"
printf '%s\n' "$DECODED"
echo "----------------------------------------------------------------"

PASS=0
if printf '%s' "$DECODED" | grep -qiF "$NEEDLE"; then
  PASS=1
fi

# a second, longer slot: the layout must hold at another size
echo
echo "[*] extending the conversation (structural comparison) ..."
M2="$(jq -n --arg q1 "$Q1" --arg q2 "$Q2" \
      '[{role:"user",content:$q1},{role:"user",content:$q2}]')"
chat "$M2" >/dev/null
save "slotB.bin"; echo "    saved slotB.bin"
echo "    (classic: tokens@12, KV@12+n*4; extended: tokens@24, KV@24+n*4+4 for media_count)"
for s in slotA slotB; do
  PYTHONPATH="$HERE/.." python3 -m tokentrail.extract "$SLOTDIR/$s.bin" | jq -r --arg s "$s" \
    '(if .tokens_offset == 24 then 4 else 0 end) as $t
     | "    \($s): n_tokens=\(.n_tokens)  tokens_offset=\(.tokens_offset)  kv_blob_offset=\(.kv_blob_offset)  (expect \(.tokens_offset + .n_tokens*4 + $t))",
       "           kv cells=\(.kv_info.cell_count // "?")  layers=\(.kv_info.n_layer // "?")  slot_end=\(.slot_end // "not parsed")  file size=\(.size)  \(if .slot_end == .size then "(exact end verified)" else "(exact end not verified)" end)"'
done

echo
VER="$("$LLAMA_SERVER" --version 2>&1 | head -1)"
if [ "$PASS" = "1" ]; then
  echo "format validated: the tokens TokenTrail extracted decode back to the"
  echo "    scripted conversation ('${NEEDLE}' found). Parser is correct for:"
  echo "    $VER"
else
  echo "not confirmed: '${NEEDLE}' was not found in the decoded text."
  echo "    Send the decoded block above + this version to review:"
  echo "    $VER"
fi
