#!/usr/bin/env bash
# Run every stage in order on one machine. Start from a later stage with: run_all.sh 04
source "$(dirname "$0")/env.sh"
FROM="${1:-00}"
for s in "$REPO"/workflow/[0-9][0-9]*_*.sh; do
  n=$(basename "$s" | cut -c1-2)
  [[ "$n" < "$FROM" ]] && continue
  log "=== $(basename "$s")"
  bash "$s"
done
log "all stages done"
