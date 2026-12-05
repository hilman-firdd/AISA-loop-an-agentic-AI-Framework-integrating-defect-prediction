#!/bin/bash
# Prints one line per event worth acting on for a running results/d4j run: errors, seed done/failed,
# power source changes, battery <25%, disk <12 GB, driver not running. Used with a log monitor.
D="/Users/macbookprom3pro/Documents/RISET/AISA-loop an agentic AI Framework integrating defect prediction/aisqa-loop/results/d4j"
tail -n 0 -F "$D/driver.log" "$D"/seed{0,1,2,3,4}/run.log 2>/dev/null \
  | grep -E --line-buffered "Traceback|Error|Killed|FAILED|done|merged|finished|seed [0-9]: start" &
prev=$(pmset -g batt | head -1 | grep -o "'.*'")   # report only changes
while true; do
  src=$(pmset -g batt | head -1 | grep -o "'.*'" ); pct=$(pmset -g batt | grep -o '[0-9]*%' | tr -d %)
  [[ "$src" != "$prev" ]] && echo "POWER: now $src (battery ${pct}%)"; prev="$src"
  [[ "$src" == *Battery* ]] && (( pct < 25 )) && echo "BATTERY LOW: ${pct}% on battery power"
  free=$(df -g / | awk 'NR==2{print $4}')
  (( free < 12 )) && echo "LOW DISK: ${free}G free"
  pgrep -f run_d4j_docker.sh >/dev/null || { echo "DRIVER NOT RUNNING"; sleep 600; }
  sleep 300
done
