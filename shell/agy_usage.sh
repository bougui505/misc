#!/usr/bin/env bash
set -euo pipefail

# Display Antigravity (agy) account quota usage.
# Usage: agy_usage.sh [--raw | --json]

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
    -h|--help)
        echo "Usage: $(basename "$0") [--raw | --json]"
        echo "  (default)  Formatted quota summary with progress bars"
        echo "  --raw      Run 'agy usage' directly"
        echo "  --json     Output raw JSON from 'agy usage --json'"
        exit 0
        ;;
    "")
        ;;
    *)
        echo "Unknown option: $1" >&2
        exit 1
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
