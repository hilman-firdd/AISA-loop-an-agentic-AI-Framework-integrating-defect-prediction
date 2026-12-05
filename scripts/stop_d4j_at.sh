#!/usr/bin/env bash
# Graceful, timed stop of a run started with scripts/run_d4j_docker.sh.
#
#   scripts/stop_d4j_at.sh HH:MM [OUT]      (OUT defaults to results/d4j)
#
# 1. Stops the driver at once (no new seeds/retries), but leaves the seed containers running.
# 2. Every seed is stopped right after it finishes its current (bug, config) cycle, i.e. as soon
#    as its checkpoint.pkl is rewritten, so no completed work is lost.
# 3. At HH:MM (today) every seed still running is stopped; only its unfinished cycle is lost
#    (the resume truncates its partial records).
# 4. Copies OUT to results/_backup/<name>_<timestamp>/ and logs everything to OUT/stop_at.log.
# Resume later with: bash OUT/resume.sh
# Start it detached from the terminal so it survives closing the session:
#   perl -e 'use POSIX qw(setsid); setsid(); exec @ARGV' nohup scripts/stop_d4j_at.sh 11:20 </dev/null >/dev/null 2>&1 &
set -o pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEADLINE="${1:?usage: stop_d4j_at.sh HH:MM [OUT]}"
OUT="${2:-$ROOT/results/d4j}"; [[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"
LOG="$OUT/stop_at.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
deadline=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%F) $DEADLINE" +%s) || exit 2
(caffeinate -dimsu -w $$ >/dev/null 2>&1 &)

pkill -f "scripts/run_d4j_docker.sh" && log "driver stopped (seed containers keep running)"
t0=$(date +%s)
log "draining: each seed stops after its current cycle; hard stop at $DEADLINE"
last() { grep -E '^seed=' "$OUT/seed$1/run.log" 2>/dev/null | tail -1 | cut -c1-80; }

while :; do
  running=$(docker ps --filter "name=^aisqa-" --format '{{.Names}}')
  [[ -z "$running" ]] && break
  for c in $running; do
    s=${c##*seed}
    m=$(stat -f %m "$OUT/seed$s/checkpoint.pkl" 2>/dev/null || echo 0)
    if (( m > t0 )); then
      docker stop -t 20 "$c" >/dev/null && log "seed $s stopped at a cycle boundary; last finished: $(last "$s")"
    fi
  done
  if (( $(date +%s) >= deadline )); then
    for c in $(docker ps --filter "name=^aisqa-" --format '{{.Names}}'); do
      docker stop -t 20 "$c" >/dev/null && log "seed ${c##*seed} stopped at $DEADLINE (its unfinished cycle is redone on resume); last finished: $(last "${c##*seed}")"
    done
    break
  fi
  sleep 10
done

for s in 0 1 2 3 4 5 6 7 8 9; do
  [[ -d "$OUT/seed$s" ]] || continue
  n=$(grep -c '"rq": "RQ2"' "$OUT/seed$s/"*.jsonl 2>/dev/null)
  log "seed $s: $n cycles saved; checkpoint $( [[ -f "$OUT/seed$s/checkpoint.pkl" ]] && echo present || echo MISSING)"
done
BK="$ROOT/results/_backup/$(basename "$OUT")_$(date +%Y%m%d_%H%M)"
mkdir -p "$(dirname "$BK")" && cp -Rp "$OUT" "$BK" && log "backup written: $BK"
log "all seeds stopped; resume with: bash $OUT/resume.sh"
