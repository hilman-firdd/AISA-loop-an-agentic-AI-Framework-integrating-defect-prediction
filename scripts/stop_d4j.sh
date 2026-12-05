#!/usr/bin/env bash
# Stop a running scripts/run_d4j_docker.sh and its containers. Progress up to the last
# finished bug of every seed is kept (checkpoint.pkl); resume by re-running the driver
# with the same settings.
pkill -f "scripts/run_d4j_docker.sh" && echo "driver stopped" || echo "driver was not running"
ids=$(docker ps -q --filter "name=^aisqa-")
if [[ -n "$ids" ]]; then docker stop -t 20 $ids >/dev/null && echo "stopped containers: $(echo $ids | wc -w)"; fi
docker ps --filter "name=^aisqa-" --format '{{.Names}}' | grep -q . && echo "WARNING: containers still running" || echo "all aisqa containers stopped"
