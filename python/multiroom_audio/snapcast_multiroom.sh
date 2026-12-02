#!/usr/bin/env bash
set -euo pipefail

FIFO_PATH="/tmp/snapfifo"
SINK_NAME="Snapcast"
PID_FILE="/tmp/snapclient_multiroom.pid"
LOG_FILE="/tmp/snapclient_multiroom.log"

detect_sony_sink() {
    local detected
    detected="$(pactl list short sinks | awk '/Sony_Sony_Audio/ {print $2; exit}')"
    if [[ -n "$detected" ]]; then
        echo "$detected"
    else
        echo "alsa_output.usb-Sony_Sony_Audio_0000000000000000-00.analog-stereo"
    fi
}

SONY_SINK="${SONY_SINK:-$(detect_sony_sink)}"

sink_exists() {
    pactl list short sinks | awk '{print $2}' | grep -Fxq "$1"
}

is_client_running() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid="$(cat "$PID_FILE" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

cmd_start() {
    if ! systemctl is-active --quiet snapserver; then
        echo "Error: snapserver service is not active."
        echo "Start it first with: sudo systemctl start snapserver"
        exit 1
    fi

    if ! sink_exists "$SONY_SINK"; then
        echo "Error: Sony MAP-S1 sink '$SONY_SINK' not found."
        echo "Available sinks:"
        pactl list short sinks
        exit 1
    fi

    if ! sink_exists "$SINK_NAME"; then
        pactl load-module module-pipe-sink \
            file="$FIFO_PATH" \
            sink_name="$SINK_NAME" \
            sink_properties=device.description=Snapcast \
            format=s16le \
            rate=48000 \
            channels=2 >/dev/null
        echo "Loaded PipeWire sink '$SINK_NAME' -> $FIFO_PATH"
    else
        echo "PipeWire sink '$SINK_NAME' is already loaded."
    fi

    pactl set-default-sink "$SINK_NAME"
    echo "Default output set to '$SINK_NAME'."

    if is_client_running; then
        echo "User snapclient is already running (PID $(cat "$PID_FILE"))."
    else
        nohup snapclient --player pulse -s "$SONY_SINK" -h 127.0.0.1 >"$LOG_FILE" 2>&1 &
        local pid=$!
        echo "$pid" >"$PID_FILE"
        sleep 0.5
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Error: snapclient failed to stay running. Log output:"
            cat "$LOG_FILE" || true
            rm -f "$PID_FILE"
            exit 1
        fi
        echo "Started user snapclient (PID $pid) -> $SONY_SINK"
    fi

    local lan_ip
    lan_ip="$(hostname -I | awk '{print $1}')"
    echo ""
    echo "Multiroom audio is ready:"
    echo "  PC LAN IP : ${lan_ip:-unknown}"
    echo "  Snapweb   : http://${lan_ip:-localhost}:1780"
    echo "  Pixel 4a  : Open Snapdroid, set Host to ${lan_ip:-<PC-IP>}, and tap Play."
}

cmd_stop() {
    if is_client_running; then
        local pid
        pid="$(cat "$PID_FILE")"
        kill "$pid" 2>/dev/null || true
        rm -f "$PID_FILE"
        echo "Stopped user snapclient (PID $pid)."
    else
        rm -f "$PID_FILE"
        echo "User snapclient is not running."
    fi

    if sink_exists "$SONY_SINK"; then
        pactl set-default-sink "$SONY_SINK"
        echo "Restored default output to '$SONY_SINK'."
    fi

    local mod_ids
    mod_ids="$(pactl list short modules | awk -v name="sink_name=$SINK_NAME" '$2 == "module-pipe-sink" && $0 ~ name {print $1}')"
    if [[ -n "$mod_ids" ]]; then
        while IFS= read -r id; do
            [[ -n "$id" ]] && pactl unload-module "$id"
        done <<<"$mod_ids"
        echo "Unloaded '$SINK_NAME' pipe-sink module."
    else
        echo "No '$SINK_NAME' pipe-sink module loaded."
    fi
}

cmd_status() {
    local srv_status
    srv_status="$(systemctl is-active snapserver 2>/dev/null || true)"
    echo "snapserver      : ${srv_status:-unknown}"

    if is_client_running; then
        echo "user snapclient : running (PID $(cat "$PID_FILE"), log: $LOG_FILE)"
    else
        echo "user snapclient : stopped"
    fi

    local default_sink
    default_sink="$(pactl get-default-sink 2>/dev/null || echo 'unknown')"
    echo "default sink    : $default_sink"
    if sink_exists "$SINK_NAME"; then
        echo "Snapcast sink   : loaded"
    else
        echo "Snapcast sink   : not loaded"
    fi
    echo "Sony USB sink   : $SONY_SINK"

    local lan_ip
    lan_ip="$(hostname -I | awk '{print $1}')"
    echo "PC LAN IP       : ${lan_ip:-unknown}"
    echo "Snapweb URL     : http://${lan_ip:-localhost}:1780"
}

usage() {
    echo "Usage: $0 {start|stop|status}"
    exit 1
}

case "${1:-}" in
    start)  cmd_start ;;
    stop)   cmd_stop ;;
    status) cmd_status ;;
    *)      usage ;;
esac
