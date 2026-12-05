#!/usr/bin/env bash
# Robust driver for experiments/run_defects4j.py inside the aisqa-d4j container.
#
# * One container (process) per seed. Seeds are independent in run_defects4j.py (DPA and
#   coordinator are re-created per seed), so a crash loses one seed, not the whole run.
# * Resumable: a finished seed gets <OUT>/seed<N>/.done and is skipped on re-invocation; an
#   unfinished seed continues from its bug-level checkpoint (experiments/checkpoint.py: DPA,
#   PPO, RNG and counter state saved after every bug), so a stop loses at most the bug in
#   progress. Stop with scripts/stop_d4j.sh, continue by running this script again with the
#   same settings.
# * Deprecated Defects4J bugs are removed from the requested id range (they cannot be
#   checked out and would abort the run).
# * Keeps the Mac awake (caffeinate) while it runs; writes a provenance manifest.
# * Merges <OUT>/seed*/<P>.jsonl into <OUT>/<P>.jsonl, which make_tables.py reads.
#
# Usage (all settings via env vars; defaults = README section 2). Start it detached from the
# terminal/IDE session (closing them must not kill a multi-day run):
#   perl -e 'use POSIX qw(setsid); setsid(); exec @ARGV' nohup scripts/run_d4j_docker.sh </dev/null >/dev/null 2>&1 &
#   scripts/run_d4j_docker.sh
#   OUT=results/d4j_trial BUGS=1-12 WARMUP=4 CONFIGS="B2 FULL" SEEDS=0 BUDGET=10 DPA=metric \
#       scripts/run_d4j_docker.sh
set -o pipefail            # (no -u: macOS bash 3.2 treats empty arrays as unbound)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CODE_DIR="${CODE_DIR:-$ROOT}"                 # source tree mounted read-only at /work
OUT="${OUT:-results/d4j}"
PROJECT="${PROJECT:-Lang}"
BUGS="${BUGS:-1-40}"
WARMUP="${WARMUP:-10}"
CONFIGS="${CONFIGS:-B2 B3 A1 A2 FULL}"
SEEDS="${SEEDS:-0 1 2 3 4}"
BUDGET="${BUDGET:-30}"
DPA="${DPA:-code}"
EXTRA="${EXTRA:-}"                            # extra flags for run_defects4j.py, e.g. "--matched-warmup --save-scores"
ORDER="${ORDER:-desc}"
PARALLEL="${PARALLEL:-1}"                     # seeds run concurrently
RETRIES="${RETRIES:-6}"                       # extra attempts for a failed seed (each resumes
                                              # from its checkpoint, e.g. after sleep/wake)
# qwen2.5-coder:7b (digest dae161e27b0e) + num_ctx 16384, see configs/Modelfile.*:
# the Ollama default context (1024 here) silently truncates long prompts from the front.
MODEL="${AISQA_LLM_MODEL:-qwen2.5-coder:7b-ctx16k}"
PROVIDER="${AISQA_LLM_PROVIDER:-openai}"
BASE_URL="${AISQA_LLM_BASE_URL:-http://host.docker.internal:11434/v1}"
MAX_TOKENS="${AISQA_LLM_MAX_TOKENS:-4096}"    # output cap (same as the Anthropic client)
LLM_TIMEOUT="${AISQA_LLM_TIMEOUT:-1800}"      # s; parallel seeds queue on one local server
# torch intra-op threads per seed: the default (all 11 cores) in 3 concurrent processes
# oversubscribes the CPU (measured 89 ms vs ~35 ms per DPA train step)
TORCH_THREADS="${TORCH_THREADS:-3}"
if [[ -z "${IMAGE:-}" ]]; then
  if [[ "$DPA" == "code" ]]; then IMAGE=aisqa-d4j-torch; else IMAGE=aisqa-d4j; fi
fi

[[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/driver.log"; }

# keep the machine awake for as long as this script lives
# (started in a subshell so it is not counted as one of our jobs below)
if command -v caffeinate >/dev/null; then (caffeinate -dimsu -w $$ >/dev/null 2>&1 &); fi

# ---- infrastructure: wait for (and if needed start) OrbStack/Docker and the local LLM server.
# Called before every attempt, so a seed that crashed because of sleep, a reboot or a server
# restart continues once everything is back.
HOST_URL="${BASE_URL/host.docker.internal/localhost}"
ensure_infra() {
  local i
  for ((i=0; i<60; i++)); do
    docker info >/dev/null 2>&1 && break
    (( i == 0 )) && { log "docker not reachable; starting OrbStack"; orbctl start >/dev/null 2>&1 || open -ga OrbStack; }
    sleep 10
  done
  docker info >/dev/null 2>&1 || { log "ERROR: docker still not reachable"; return 1; }
  if [[ "$PROVIDER" == "openai" && "$HOST_URL" == *localhost:11434* ]]; then
    for ((i=0; i<60; i++)); do
      curl -fsS -m 10 "$HOST_URL/models" >/dev/null 2>&1 && return 0
      if (( i == 0 )) && ! pgrep -x ollama >/dev/null; then
        log "ollama not running; starting 'ollama serve' (log: $OUT/ollama_serve.log)"
        OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-6}" OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}" \
          perl -e 'use POSIX qw(setsid); setsid(); exec @ARGV' nohup ollama serve \
          </dev/null >>"$OUT/ollama_serve.log" 2>&1 &
      fi
      sleep 10
    done
    log "ERROR: LLM endpoint $HOST_URL not reachable"; return 1
  fi
}
ensure_infra || exit 2
docker image inspect "$IMAGE" >/dev/null 2>&1 || { log "ERROR: image $IMAGE not found"; exit 2; }

# ---- expand the bug range and drop deprecated ids -----------------------------------------
expand() { local out=() a b p; IFS=',' read -ra parts <<<"$1"
  for p in "${parts[@]}"; do a=${p%-*}; b=${p#*-}; for ((i=a; i<=b; i++)); do out+=("$i"); done; done
  echo "${out[@]}"; }
DEPRECATED="$(docker run --rm "$IMAGE" defects4j bids -p "$PROJECT" -D 2>/dev/null | tr '\n' ' ')"
KEEP=(); DROPPED=()
for b in $(expand "$BUGS"); do
  if [[ " $DEPRECATED " == *" $b "* ]]; then DROPPED+=("$b"); else KEEP+=("$b"); fi
done
BUG_ARG="$(IFS=,; echo "${KEEP[*]}")"
log "project=$PROJECT bugs=$BUGS -> ${#KEEP[@]} active (dropped deprecated: ${DROPPED[*]:-none})"
log "warmup=$WARMUP configs=[$CONFIGS] seeds=[$SEEDS] budget=$BUDGET dpa=$DPA model=$MODEL image=$IMAGE parallel=$PARALLEL"

# ---- provenance manifest --------------------------------------------------------------------
MODEL_DIGEST="$(ollama list 2>/dev/null | awk -v m="$MODEL" '$1==m{print $2}')"
MODEL_PARAMS="$(ollama show "$MODEL" --parameters 2>/dev/null | tr -s ' ' | tr '\n' ';' | sed 's/"/'"'"'/g')"
MODEL_BASE="$(ollama show "$MODEL" --modelfile 2>/dev/null | awk '/^FROM /{print $2; exit}' | sed 's|.*/||')"
CODE_SHA="$(cd "$CODE_DIR" && find aisqa experiments -name '*.py' -print0 | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -c1-16)"
D4J_REF="$(docker run --rm "$IMAGE" bash -c 'cd /opt/defects4j && git describe --tags 2>/dev/null')"
MANIFEST="$OUT/run_manifest.json"
if [[ -f "$MANIFEST" ]]; then            # resuming: keep the original, record this invocation
  grep -q "\"code_sha256_16\": \"$CODE_SHA\"" "$MANIFEST" \
    || log "WARNING: code differs from the original run_manifest.json (code_sha256_16=$CODE_SHA)"
  MANIFEST="$OUT/run_manifest_resume_$(date +%Y%m%d_%H%M%S).json"
fi
cat > "$MANIFEST" <<EOF
{
  "started": "$(date -u +%FT%TZ)",
  "project": "$PROJECT", "bugs_requested": "$BUGS", "bugs_run": "$BUG_ARG",
  "deprecated_dropped": "${DROPPED[*]:-}", "warmup": $WARMUP, "order": "$ORDER",
  "configs": "$CONFIGS", "seeds": "$SEEDS", "budget": $BUDGET, "dpa": "$DPA", "extra_args": "$EXTRA",
  "llm_provider": "$PROVIDER", "llm_model": "$MODEL", "llm_model_digest": "$MODEL_DIGEST",
  "llm_model_params": "$MODEL_PARAMS", "llm_weights_blob": "$MODEL_BASE",
  "llm_base_url": "$BASE_URL", "llm_max_tokens": $MAX_TOKENS, "llm_timeout_s": $LLM_TIMEOUT,
  "image": "$IMAGE",
  "image_id": "$(docker image inspect -f '{{.Id}}' "$IMAGE" | cut -c8-19)",
  "torch_threads": $TORCH_THREADS, "defects4j": "$D4J_REF", "code_dir": "$CODE_DIR", "code_sha256_16": "$CODE_SHA",
  "one_process_per_seed": true
}
EOF

# one-command resume with exactly these settings (after a stop, sleep, crash or reboot)
cat > "$OUT/resume.sh" <<RESUME
#!/usr/bin/env bash
# generated by scripts/run_d4j_docker.sh: continue this run where it stopped
cd "$ROOT" && OUT="$OUT" PROJECT="$PROJECT" BUGS="$BUGS" WARMUP="$WARMUP" CONFIGS="$CONFIGS" \\
  SEEDS="$SEEDS" BUDGET="$BUDGET" DPA="$DPA" EXTRA="$EXTRA" ORDER="$ORDER" PARALLEL="$PARALLEL" RETRIES="$RETRIES" \\
  AISQA_LLM_PROVIDER="$PROVIDER" AISQA_LLM_MODEL="$MODEL" AISQA_LLM_BASE_URL="$BASE_URL" \\
  AISQA_LLM_MAX_TOKENS="$MAX_TOKENS" AISQA_LLM_TIMEOUT="$LLM_TIMEOUT" TORCH_THREADS="$TORCH_THREADS" \\
  IMAGE="$IMAGE" perl -e 'use POSIX qw(setsid); setsid(); exec @ARGV' \\
  nohup scripts/run_d4j_docker.sh </dev/null >/dev/null 2>&1 &
echo "resumed; progress: tail -f '$OUT/driver.log'"
RESUME
chmod +x "$OUT/resume.sh"

# ---- one seed -------------------------------------------------------------------------------
run_seed() {
  local s=$1 dir="$OUT/seed$1" attempt rc
  if [[ -f "$dir/.done" ]]; then log "seed $s already done, skipping"; return 0; fi
  for ((attempt=0; attempt<=RETRIES; attempt++)); do
    if (( attempt > 0 )); then sleep 60; ensure_infra || continue; fi
    # the parent OUT is mounted (not the seed dir): re-creating a bind-mounted dir leaves a
    # stale mount in OrbStack ("FileExistsError: /out")
    local resume=""
    if [[ -f "$dir/checkpoint.pkl" ]]; then
      resume="--resume"; log "seed $s: resume from checkpoint (attempt $((attempt+1)))"
    else
      rm -rf "$dir"; mkdir -p "$dir"; log "seed $s: start (attempt $((attempt+1)))"
    fi
    docker rm -f "aisqa-${PROJECT}-seed$s" >/dev/null 2>&1
    docker run --rm --name "aisqa-${PROJECT}-seed$s" \
      -v "$CODE_DIR":/work:ro -v "$OUT":/out \
      -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
      -e OMP_NUM_THREADS="$TORCH_THREADS" -e MKL_NUM_THREADS="$TORCH_THREADS" \
      -e AISQA_LLM_PROVIDER="$PROVIDER" -e AISQA_LLM_BASE_URL="$BASE_URL" -e AISQA_LLM_MODEL="$MODEL" \
      -e AISQA_LLM_MAX_TOKENS="$MAX_TOKENS" -e AISQA_LLM_TIMEOUT="$LLM_TIMEOUT" \
      -e OPENAI_API_KEY="${OPENAI_API_KEY:-}" -e ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}" \
      "$IMAGE" python experiments/run_defects4j.py --project "$PROJECT" --bugs "$BUG_ARG" \
        --warmup "$WARMUP" --order "$ORDER" --configs $CONFIGS --seeds "$s" --budget "$BUDGET" \
        --dpa "$DPA" $EXTRA --out "/out/seed$s" $resume >>"$dir/run.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then touch "$dir/.done"; log "seed $s: done"; return 0; fi
    log "seed $s: FAILED rc=$rc (tail of $dir/run.log below)"; tail -5 "$dir/run.log" | tee -a "$OUT/driver.log"
  done
  return 1
}

# ---- run seeds (bounded parallelism) --------------------------------------------------------
pids=(); fail=0
for s in $SEEDS; do
  # wait for a free slot *before* starting (at most PARALLEL seeds run at once)
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do sleep 20; done
  run_seed "$s" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done

# ---- merge for make_tables.py ---------------------------------------------------------------
all_done=1
for s in $SEEDS; do [[ -f "$OUT/seed$s/.done" ]] || all_done=0; done
if (( all_done )); then
  : > "$OUT/$PROJECT.jsonl"
  for s in $SEEDS; do cat "$OUT/seed$s/$PROJECT.jsonl" >> "$OUT/$PROJECT.jsonl"; cp "$OUT"/seed"$s"/policy_*.json "$OUT"/ 2>/dev/null; done
  log "merged $(wc -l < "$OUT/$PROJECT.jsonl") records into $OUT/$PROJECT.jsonl"
else
  log "not all seeds finished; $OUT/$PROJECT.jsonl NOT written (re-run this script to resume)"
fi
log "finished (fail=$fail)"
exit $fail
