#!/usr/bin/env bash
set -euo pipefail

HOST="192.168.1.24"
BASE_URL="http://$HOST/sws/app/information"
PRINTER="Samsung-M283x"

supplies=$(curl -sf --max-time 5 "$BASE_URL/supplies/supplies.json") || {
  echo "Error: Could not reach printer at $HOST" >&2
  exit 1
}
home=$(curl -sf --max-time 5 "$BASE_URL/home/home.json") || {
  echo "Error: Could not reach printer at $HOST" >&2
  exit 1
}
counters=$(curl -sf --max-time 5 "$BASE_URL/counters/counters.json") || {
  echo "Error: Could not reach printer at $HOST" >&2
  exit 1
}

read -r toner_rem toner_cnt toner_capa toner_id drum_rem drum_cnt drum_capa drum_id < <(
  awk '
    /toner_black:/ { section="toner" }
    /drum_black:/  { section="drum" }
    /}/            { section="" }
    /remaining:/   { gsub(/[^0-9]/, "", $2); if (section=="toner") tr=$2; else if (section=="drum") dr=$2 }
    /cnt:/         { gsub(/[^0-9]/, "", $2); if (section=="toner") tc=$2; else if (section=="drum") dc=$2 }
    /capa:/        { gsub(/[^0-9]/, "", $2); if (section=="toner") tca=$2; else if (section=="drum") dca=$2 }
    /id:/          { gsub(/[" ,\r]/, "", $2);  if (section=="toner") tid=$2; else if (section=="drum") did=$2 }
    END            { print tr, tc, tca, (tid ? tid : "unknown"), dr, dc, dca, (did ? did : "unknown") }
  ' <<< "$supplies"
)

read -r alert_total < <(
  awk '/GXI_ACTIVE_ALERT_TOTAL:/ { gsub(/[^0-9]/, "", $2); print $2 }' <<< "$home"
)
alert_msgs=$(
  awk -F'"' '/status[1-4]:/ && $2 != "" { print $2 }' <<< "$home" | paste -sd ', ' -
)

read -r simplex_cnt duplex_cnt < <(
  awk '
    /GXI_BILLING_SIMPLEX_BW_PRINT_CNT:/ { gsub(/[^0-9]/, "", $2); s=$2 }
    /GXI_BILLING_DUPLEX_BW_PRINT_CNT:/  { gsub(/[^0-9]/, "", $2); d=$2 }
    END { print (s ? s : 0), (d ? d : 0) }
  ' <<< "$counters"
)
total_cnt=$(( simplex_cnt + duplex_cnt ))

read -r toner_save quality < <(
  lpoptions -p "$PRINTER" -l 2>/dev/null | awk '
    /^TonerSaveMode\// { for (i=1; i<=NF; i++) if ($i ~ /^\*/) { sub(/^\*/, "", $i); ts=$i } }
    /^Quality\//       { for (i=1; i<=NF; i++) if ($i ~ /^\*/) { sub(/^\*/, "", $i); q=$i } }
    END                { print (ts ? ts : "unknown"), (q ? q : "unknown") }
  '
)

cups_state=$(
  lpstat -p "$PRINTER" 2>/dev/null | awk '
    /^printer / {
      if ($0 ~ /is idle/) print "idle"
      else if ($0 ~ /now printing/) print "printing"
      else if ($0 ~ /disabled/) print "disabled"
      else print "unknown"
      exit
    }
  '
)
cups_state=${cups_state:-unknown}
queued_jobs=$(lpstat -o "$PRINTER" 2>/dev/null | wc -l)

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

echo "Samsung M283x ($HOST)"
printf "  %-8s %s %3d%% (%d / %d pages, %s)\n" "Toner:" "$(bar "$toner_rem")" "$toner_rem" "$toner_cnt" "$toner_capa" "$toner_id"
printf "  %-8s %s %3d%% (%d / %d pages, %s)\n" "Drum:"  "$(bar "$drum_rem")"  "$drum_rem"  "$drum_cnt"  "$drum_capa"  "$drum_id"
printf "  %-8s %s (%s)\n"                     "Mode:"  "$toner_save" "$quality"
printf "  %-8s %s (%d queued, %d alerts)\n"    "Status:" "$cups_state" "$queued_jobs" "${alert_total:-0}"
if [[ -n "$alert_msgs" ]]; then
  printf "  \033[33m%-8s %s\033[0m\n"          "Alerts:" "$alert_msgs"
fi
printf "  %-8s %d pages printed (%d simplex, %d duplex)\n" "Total:" "$total_cnt" "$simplex_cnt" "$duplex_cnt"
