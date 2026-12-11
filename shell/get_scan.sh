#!/usr/bin/env bash
set -euo pipefail

REMOTE=""
REMOTE_DIR="Documents/Scans"
MAX_AGE=15
FORCE=false
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Fetch the most recent scan from Google Drive via rclone, check that it is no
older than MAX_AGE minutes, download it to the current directory, and remove it
from Google Drive.

Options:
  -r, --remote <name>       rclone remote name (auto-detected if omitted)
  -d, --dir <path>          remote directory (default: Documents/Scans)
  -m, --max-age <minutes>   maximum file age in minutes (default: 15)
  -f, --force               overwrite local file if it already exists
  -n, --dry-run             show what would be done without modifying files
  -h, --help                show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--remote)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires an argument." >&2
                exit 1
            fi
            REMOTE="${2%:}"
            shift 2
            ;;
        -d|--dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires an argument." >&2
                exit 1
            fi
            REMOTE_DIR="$2"
            shift 2
            ;;
        -m|--max-age)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires an argument." >&2
                exit 1
            fi
            MAX_AGE="$2"
            shift 2
            ;;
        -f|--force)
            FORCE=true
            shift
            ;;
        -n|--dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

for cmd in rclone python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Error: Required command '$cmd' not found on PATH." >&2
        exit 1
    fi
done

if [[ -z "$REMOTE" ]]; then
    mapfile -t REMOTES < <(rclone listremotes 2>/dev/null | sed 's/:$//' | sed '/^$/d')
    if [[ ${#REMOTES[@]} -eq 0 ]]; then
        echo "Error: No rclone remotes configured. Run 'rclone config' first." >&2
        exit 1
    elif [[ ${#REMOTES[@]} -eq 1 ]]; then
        REMOTE="${REMOTES[0]}"
    else
        DRIVE_MATCHES=()
        for r in "${REMOTES[@]}"; do
            if [[ "${r,,}" == *drive* ]]; then
                DRIVE_MATCHES+=("$r")
            fi
        done
        if [[ ${#DRIVE_MATCHES[@]} -eq 1 ]]; then
            REMOTE="${DRIVE_MATCHES[0]}"
        else
            echo "Error: Could not auto-detect a single Google Drive remote." >&2
            echo "Available remotes: ${REMOTES[*]}" >&2
            echo "Specify one with -r/--remote." >&2
            exit 1
        fi
    fi
fi

LSJSON_OUT="$(rclone lsjson --files-only --max-depth 1 "${REMOTE}:${REMOTE_DIR}")"

PARSED="$(printf '%s' "$LSJSON_OUT" | python3 -c '
import json, os, sys, unicodedata
from datetime import datetime, timezone

max_age = float(sys.argv[1])
data = json.load(sys.stdin)
if not data:
    print("EMPTY\t0\t\t")
    sys.exit(0)

def parse_time(s):
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)

latest = max(data, key=lambda item: parse_time(item["ModTime"]))
mod_time = parse_time(latest["ModTime"])
age_minutes = (datetime.now(timezone.utc) - mod_time).total_seconds() / 60.0
status = "TOO_OLD" if age_minutes > max_age else "OK"
name = latest["Name"]
norm_name = unicodedata.normalize("NFC", name)
prefix = "numérisé_"
if norm_name.startswith(prefix):
    stem, ext = os.path.splitext(norm_name[len(prefix):])
    local_name = f"{stem}_scan{ext}"
else:
    local_name = name
print(f"{status}\t{age_minutes:.2f}\t{name}\t{local_name}")
' "$MAX_AGE")"

IFS=$'\t' read -r STATUS AGE_MINUTES FILENAME LOCAL_FILENAME <<< "$PARSED"

if [[ "$STATUS" == "EMPTY" ]]; then
    echo "No files found in ${REMOTE}:${REMOTE_DIR}."
    exit 0
fi

if [[ "$STATUS" == "TOO_OLD" ]]; then
    echo "Latest file '${FILENAME}' is ${AGE_MINUTES} minutes old (older than ${MAX_AGE} minutes). Not downloading or removing."
    exit 1
fi

if [[ -e "./${LOCAL_FILENAME}" && "$FORCE" != "true" ]]; then
    echo "Error: Local file './${LOCAL_FILENAME}' already exists. Use --force to overwrite." >&2
    exit 1
fi

if [[ "$DRY_RUN" == "true" ]]; then
    echo "[dry-run] Would run: rclone copyto \"${REMOTE}:${REMOTE_DIR}/${FILENAME}\" \"./${LOCAL_FILENAME}\""
    echo "[dry-run] Would run: rclone deletefile \"${REMOTE}:${REMOTE_DIR}/${FILENAME}\""
    exit 0
fi

rclone copyto "${REMOTE}:${REMOTE_DIR}/${FILENAME}" "./${LOCAL_FILENAME}"

if [[ ! -f "./${LOCAL_FILENAME}" ]]; then
    echo "Error: Download verification failed; './${LOCAL_FILENAME}' not found." >&2
    exit 1
fi

rclone deletefile "${REMOTE}:${REMOTE_DIR}/${FILENAME}"
echo "Downloaded './${LOCAL_FILENAME}' (${AGE_MINUTES} min old) and removed '${FILENAME}' from ${REMOTE}:${REMOTE_DIR}."
