#!/usr/bin/env bash
# Guard against large files entering the repository.
#
#   scripts/check_large_files.sh --staged        # pre-commit: files staged for commit
#   scripts/check_large_files.sh <rev-range>     # CI: every blob added in a range, e.g. base..head
#   scripts/check_large_files.sh --all           # audit: every blob in the whole history
#
# Checks blobs, not just the final tree: a file added and later deleted still stays in
# history and bloats every clone, so the range mode looks at every commit in the push/PR.
#
# Thresholds (bytes) can be overridden with environment variables:
#   LARGE_FILE_WARN_BYTES  (default  5 MiB)  -> warning, does not fail
#   LARGE_FILE_MAX_BYTES   (default 20 MiB)  -> error, exit 1
# A path can be exempted by listing it (one glob per line) in .largefiles-allow.
set -euo pipefail

WARN=${LARGE_FILE_WARN_BYTES:-5242880}
MAX=${LARGE_FILE_MAX_BYTES:-20971520}
ROOT=$(git rev-parse --show-toplevel)
ALLOW_FILE="$ROOT/.largefiles-allow"

human() { awk -v b="$1" 'BEGIN{ split("B KiB MiB GiB",u," "); i=1; while (b>=1024 && i<4) {b/=1024; i++} printf (i==1?"%d %s":"%.1f %s"), b, u[i] }'; }

allowed() {
  [ -f "$ALLOW_FILE" ] || return 1
  local p="$1" g
  while IFS= read -r g || [ -n "$g" ]; do
    g=${g%$'\r'}
    case "$g" in ''|'#'*) continue ;; esac
    # shellcheck disable=SC2053
    [[ "$p" == $g ]] && return 0
  done < "$ALLOW_FILE"
  return 1
}

# Emit "<size>\t<path>" lines for the blobs to check.
list_blobs() {
  case "${1:-}" in
    --staged)
      git diff --cached --name-only --diff-filter=ACMR -z |
        while IFS= read -r -d '' p; do
          printf '%s\t%s\n' "$(git cat-file -s ":$p")" "$p"
        done
      ;;
    --all)
      git rev-list --objects --all |
        git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' |
        awk '$1=="blob" && $3!="" { s=$2; $1=""; $2=""; sub(/^  /,""); print s "\t" $0 }'
      ;;
    "")
      echo "usage: $0 --staged | --all | <rev-range>" >&2; exit 2
      ;;
    *)
      # shellcheck disable=SC2086
      git rev-list --objects $1 |
        git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' |
        awk '$1=="blob" && $3!="" { s=$2; $1=""; $2=""; sub(/^  /,""); print s "\t" $0 }'
      ;;
  esac
}

gha() { [ -n "${GITHUB_ACTIONS:-}" ]; }

errors=0 warnings=0
summary=""
while IFS=$'\t' read -r size path; do
  [ -n "$path" ] || continue
  if [ "$size" -ge "$MAX" ]; then
    if allowed "$path"; then
      echo "allowed (in .largefiles-allow): $path ($(human "$size"))"
      continue
    fi
    errors=$((errors + 1))
    msg="$path is $(human "$size") (limit $(human "$MAX"))"
    if gha; then echo "::error file=$path,title=File too large::$msg"; else echo "ERROR   $msg" >&2; fi
    summary+="| :x: | \`$path\` | $(human "$size") |"$'\n'
  elif [ "$size" -ge "$WARN" ]; then
    allowed "$path" && continue
    warnings=$((warnings + 1))
    msg="$path is $(human "$size") (warning at $(human "$WARN"))"
    if gha; then echo "::warning file=$path,title=Large file::$msg"; else echo "WARNING $msg" >&2; fi
    summary+="| :warning: | \`$path\` | $(human "$size") |"$'\n'
  fi
done < <(list_blobs "${1:-}" | sort -u)

if gha && [ -n "${GITHUB_STEP_SUMMARY:-}" ] && [ -n "$summary" ]; then
  {
    echo "### Large files"
    echo
    echo "| | path | size |"
    echo "|---|---|---|"
    printf '%s' "$summary"
    echo
    echo "Warn at $(human "$WARN"), fail at $(human "$MAX"). Keep slot files, memory images, models and"
    echo "third-party binaries out of git (see .gitignore); share them via the team drive with a hashed manifest."
  } >> "$GITHUB_STEP_SUMMARY"
fi

if [ "$errors" -gt 0 ]; then
  cat >&2 <<EOF

$errors file(s) over $(human "$MAX"). Large evidence (slot .bin files, memory images, GGUF models,
llama.cpp binaries) must not be committed. Unstage with:  git restore --staged <path>
and add the path to .gitignore. If a file was already committed, remove it from the commit
(git commit --amend, or an interactive rebase) before pushing: deleting it in a later commit
does not shrink the repository history.
EOF
  exit 1
fi
[ "$warnings" -gt 0 ] && echo "$warnings large file(s) warned about; commit allowed." >&2
exit 0
