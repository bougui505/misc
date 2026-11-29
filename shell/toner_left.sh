#!/usr/bin/env bash
set -euo pipefail

URL="http://192.168.1.24/sws/app/information/home/home.json"

data=$(curl -sf --max-time 5 "$URL") || {
  echo "Error: Could not reach printer at 192.168.1.24" >&2
  exit 1
}

read -r toner_rem toner_cnt drum_rem < <(
  awk '
    /toner_black:/ { section="toner" }
    /drum_black:/  { section="drum" }
    /}/            { section="" }
    /remaining:/   { gsub(/[^0-9]/, "", $2); if (section=="toner") tr=$2; else if (section=="drum") dr=$2 }
    /cnt:/         { gsub(/[^0-9]/, "", $2); if (section=="toner") tc=$2 }
    END            { print tr, tc, dr }
  ' <<< "$data"
)

bar() {
  local pct=$1 width=20
  local filled=$(( pct * width / 100 ))
  local empty=$(( width - filled ))
  local color="\033[32m" # green
  (( pct < 30 )) && color="\033[33m" # yellow
  (( pct < 15 )) && color="\033[31m" # red

  local filled_str="" empty_str=""
  (( filled > 0 )) && filled_str=$(printf '█%.0s' $(seq 1 "$filled"))
  (( empty > 0 ))  && empty_str=$(printf '░%.0s' $(seq 1 "$empty"))

  printf "${color}%s\033[90m%s\033[0m" "$filled_str" "$empty_str"
}

read -r toner_save quality < <(
  lpoptions -p Samsung-M283x -l 2>/dev/null | awk '
    /^TonerSaveMode\// { for (i=1; i<=NF; i++) if ($i ~ /^\*/) { sub(/^\*/, "", $i); ts=$i } }
    /^Quality\//       { for (i=1; i<=NF; i++) if ($i ~ /^\*/) { sub(/^\*/, "", $i); q=$i } }
    END                { print (ts ? ts : "unknown"), (q ? q : "unknown") }
  '
)

echo "Samsung M283x Supply Levels"
printf "  %-8s %s %3d%% (%d pages printed)\n" "Toner:" "$(bar "$toner_rem")" "$toner_rem" "$toner_cnt"
printf "  %-8s %s %3d%%\n"                    "Drum:"  "$(bar "$drum_rem")"  "$drum_rem"
printf "  %-8s %s (%s)\n"                     "Mode:"  "$toner_save" "$quality"
