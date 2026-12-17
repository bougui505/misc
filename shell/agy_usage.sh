#!/usr/bin/env bash
set -euo pipefail

# Display Antigravity (agy) account quota usage and CO2eq estimate.
# Usage: agy_usage.sh [--raw | --json | --quota-only] [estimate_agy_co2.py options...]

CO2_SCRIPT="/home/bougui/source/misc/python/estimate_agy_co2.py"
QUOTA_ONLY=0

if ! command -v agy >/dev/null 2>&1; then
    echo "Error: 'agy' CLI not found in PATH." >&2
    exit 1
fi

case "${1:-}" in
    --raw)
        exec agy usage
        ;;
    --json)
        exec agy usage --json
        ;;
    --quota-only)
        QUOTA_ONLY=1
        shift
        ;;
    -h|--help)
        echo "Usage: $(basename "$0") [--raw | --json | --quota-only] [co2 options...]"
        echo "  (default)     Formatted quota summary + energy/CO2eq estimate"
        echo "  --raw         Run 'agy usage' directly"
        echo "  --json        Output raw JSON from 'agy usage --json'"
        echo "  --quota-only  Show only the quota summary"
        echo "  co2 options   Passed to estimate_agy_co2.py (e.g. --by-date, --last-week)"
        exit 0
        ;;
    *)
        ;;
esac

if ! command -v python3 >/dev/null 2>&1; then
    exec agy usage
fi

agy usage --json | python3 -c '
import json, sys
from datetime import datetime, timezone

WINDOW_HOURS = {"weekly": 7 * 24, "5h": 5}

data = json.load(sys.stdin)
groups = data.get("command", {}).get("data", {}).get("groups", [])
if not groups:
    print(data.get("response", "No usage data available."))
    sys.exit(0)

now = datetime.now(timezone.utc)

for g in groups:
    gname = g["name"]
    print(f"\n\033[1m{gname}\033[0m")
    for b in g.get("buckets", []):
        bname = b["name"]
        frac = b.get("remaining_fraction", 0.0)
        pct = round(frac * 100)
        filled = round(frac * 20)
        bar = "█" * filled + "░" * (20 - filled)
        reset = b.get("reset_time", "")
        window = b.get("window", "")
        pace_info = ""
        if reset:
            try:
                dt = datetime.fromisoformat(reset.replace("Z", "+00:00"))
                hours_left = max((dt - now).total_seconds() / 3600.0, 0.0)
                if hours_left >= 24:
                    left_str = f"{int(hours_left // 24)}d {int(hours_left % 24)}h"
                else:
                    left_str = f"{int(hours_left)}h {int((hours_left % 1) * 60)}m"

                win_h = WINDOW_HOURS.get(window)
                if win_h and hours_left > 0:
                    ideal_rem = min(hours_left / win_h, 1.0)
                    ideal_pct = round(ideal_rem * 100)
                    diff_pct = round((frac - ideal_rem) * 100)
                    sign = "+" if diff_pct >= 0 else ""

                    if diff_pct >= 0:
                        status = "\033[32mOK\033[0m"
                    elif diff_pct >= -15:
                        status = "\033[33mWATCH\033[0m"
                    else:
                        status = "\033[31mSLOW DOWN\033[0m"

                    elapsed_h = max(win_h - hours_left, 0.01)
                    used_pct = (1.0 - frac) * 100.0
                    if window == "weekly":
                        max_rate = (frac * 100) / (hours_left / 24.0)
                        burn_rate = used_pct / (elapsed_h / 24.0)
                        unit = "%/d"
                    else:
                        max_rate = (frac * 100) / hours_left
                        burn_rate = used_pct / elapsed_h
                        unit = "%/h"

                    pace_info = (
                        f" | {status} ({sign}{diff_pct}% vs {ideal_pct}% ideal)"
                        f" | left: {left_str}"
                        f" | burn: {burn_rate:.1f}{unit}, max: {max_rate:.1f}{unit}"
                    )
                else:
                    pace_info = f" | left: {left_str}"
                reset_str = dt.astimezone().strftime("%Y-%m-%d %H:%M %Z")
            except ValueError:
                reset_str = reset
        else:
            reset_str = "—"
        print(f"  {bname:<26} [{bar}] {pct:3d}%  (resets: {reset_str}{pace_info})")
print()
'

if [ "$QUOTA_ONLY" -eq 0 ] && [ -f "$CO2_SCRIPT" ]; then
    if [ "$#" -eq 0 ]; then
        SINCE_30D="$(date -d "30 days ago" +%Y-%m-%d)"
        SINCE_DATE="$(date -d "2 days ago" +%Y-%m-%d)"
        python3 "$CO2_SCRIPT" --by-date --since "$SINCE_30D" | python3 -c '
import os, re, sys
use_color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
for line in sys.stdin:
    m = re.match(r"^\s*Your daily avg \((\d+) active day\(s\)\):\s+([\d.]+) Wh/day \(([\d.]+) gCO2eq/day\)", line)
    if m:
        days, wh, g = m.group(1), m.group(2), float(m.group(3))
        pct = (g / 5479.45) * 100.0
        if use_color:
            color = "\033[31m" if pct >= 5.0 else ("\033[33m" if pct >= 2.5 else "\033[32m")
            reset = "\033[0m"
        else:
            color = reset = ""
        print(f"Last 30d daily avg ({days} active day(s)): {wh} Wh/day ({g:.2f} gCO2eq/day) | {color}{pct:.2f}% budget{reset}")
        break
'
        if [ -t 1 ]; then
            FORCE_COLOR=1 python3 "$CO2_SCRIPT" --by-date --since "$SINCE_DATE" | sed -n '/^Daily breakdown/,$p'
        else
            python3 "$CO2_SCRIPT" --by-date --since "$SINCE_DATE" | sed -n '/^Daily breakdown/,$p'
        fi
    else
        python3 "$CO2_SCRIPT" "$@"
    fi
fi
