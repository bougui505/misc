#!/usr/bin/env python3
"""KDE/X11 system tray icon showing today's AI 1.5C Paris carbon budget usage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import html
import os
import re
import signal
import subprocess
import sys

from PyQt6.QtCore import QEvent, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QCursor, QFont, QIcon, QKeyEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

AGY_USAGE_BIN = "/home/bougui/bin/agy-usage"
CO2_SCRIPT = "/home/bougui/source/misc/python/estimate_agy_co2.py"
DEFAULT_HIGH_BUDGET_PCT = 5.0

COLOR_GREEN = QColor("#22c55e")
COLOR_ORANGE = QColor("#f59e0b")
COLOR_RED = QColor("#ef4444")
COLOR_BG = QColor(24, 24, 27, 220)
COLOR_TRACK = QColor(113, 113, 122, 90)
COLOR_TEXT = QColor("#fafafa")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LINE_RE = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2}):\s+(\d+)\s+turns\s+\|\s+([\d.]+)\s+Wh\s+\|\s+"
    r"([\d.]+)\s+gCO2eq\s+\|\s+([\d.]+)%\s+budget(?:\s+\|\s+([^|]+?)\s+ctx/turn\s+\|\s+(.+))?"
)


@dataclass
class DailyUsage:
    day: str
    turns: int = 0
    wh: float = 0.0
    gco2eq: float = 0.0
    budget_pct: float = 0.0
    ctx_per_turn: str = ""
    models: str = ""
    error: str | None = None


def fetch_today_usage() -> DailyUsage:
    today = date.today().isoformat()
    try:
        proc = subprocess.run(
            [sys.executable, CO2_SCRIPT, "--by-date", "--since", today],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return DailyUsage(day=today, error=str(exc))

    if proc.returncode != 0:
        err = proc.stderr.strip() or f"exit {proc.returncode}"
        return DailyUsage(day=today, error=err)

    for raw_line in proc.stdout.splitlines():
        line = ANSI_RE.sub("", raw_line)
        match = LINE_RE.match(line)
        if match and match.group(1) == today:
            return DailyUsage(
                day=today,
                turns=int(match.group(2)),
                wh=float(match.group(3)),
                gco2eq=float(match.group(4)),
                budget_pct=float(match.group(5)),
                ctx_per_turn=(match.group(6) or "").strip(),
                models=(match.group(7) or "").strip(),
            )

    return DailyUsage(day=today)


def status_color(budget_pct: float, high_budget_pct: float) -> QColor:
    if budget_pct >= high_budget_pct:
        return COLOR_RED
    if budget_pct >= high_budget_pct * 0.5:
        return COLOR_ORANGE
    return COLOR_GREEN


def render_tray_icon(budget_pct: float, high_budget_pct: float, size: int = 128) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Subtle dark circular backing so the ring & text pop on any panel theme
    margin = size * 0.06
    bg_rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(COLOR_BG)
    painter.drawEllipse(bg_rect)

    stroke = size * 0.12
    ring_margin = margin + stroke * 0.65
    ring_rect = QRectF(ring_margin, ring_margin, size - 2 * ring_margin, size - 2 * ring_margin)

    # Background track
    track_pen = QPen(COLOR_TRACK, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(track_pen)
    painter.drawEllipse(ring_rect)

    # Progress arc scaled against high_budget_pct (100% of ring = high_budget_pct)
    color = status_color(budget_pct, high_budget_pct)
    ratio = min(max(budget_pct / high_budget_pct, 0.0), 1.0)
    if ratio > 0:
        arc_pen = QPen(color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(arc_pen)
        # Qt angles are in 1/16th of a degree; 90*16 is 12 o'clock, negative is clockwise
        painter.drawArc(ring_rect, 90 * 16, int(-ratio * 360 * 16))

    # Compact percentage label in the center
    if budget_pct >= 10.0:
        label = f"{budget_pct:.0f}%"
        font_size = int(size * 0.24)
    else:
        label = f"{budget_pct:.1f}"
        font_size = int(size * 0.27)

    font = QFont("Sans Serif", font_size, QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(COLOR_TEXT)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, label)

    painter.end()
    return QIcon(pixmap)


class UsageWorker(QThread):
    finished_usage = pyqtSignal(object)

    def run(self) -> None:
        self.finished_usage.emit(fetch_today_usage())


ANSI_COLOR_MAP = {
    "30": "#71717a",
    "31": "#ef4444",
    "32": "#22c55e",
    "33": "#f59e0b",
    "34": "#3b82f6",
    "35": "#a855f7",
    "36": "#06b6d4",
    "37": "#e4e4e7",
    "90": "#71717a",
    "91": "#f87171",
    "92": "#4ade80",
    "93": "#fbbf24",
    "94": "#60a5fa",
    "95": "#c084fc",
    "96": "#22d3ee",
    "97": "#ffffff",
}


def ansi_to_html(text: str) -> str:
    parts: list[str] = []
    pos = 0
    open_spans = 0
    for match in ANSI_RE.finditer(text):
        parts.append(html.escape(text[pos : match.start()]))
        codes = match.group(0)[2:-1].split(";")
        for code in codes:
            if code in ("0", ""):
                parts.append("</span>" * open_spans)
                open_spans = 0
            elif code == "1":
                parts.append('<span style="font-weight:bold;">')
                open_spans += 1
            elif code == "2":
                parts.append('<span style="color:#a1a1aa;">')
                open_spans += 1
            elif code in ANSI_COLOR_MAP:
                parts.append(f'<span style="color:{ANSI_COLOR_MAP[code]};">')
                open_spans += 1
        pos = match.end()
    parts.append(html.escape(text[pos:]))
    parts.append("</span>" * open_spans)
    return (
        '<pre style="margin:0; font-family:monospace; font-size:9pt; '
        f'color:#e4e4e7; white-space:pre;">{"".join(parts)}</pre>'
    )


class FullUsageWorker(QThread):
    finished_html = pyqtSignal(str)

    def run(self) -> None:
        try:
            env = os.environ.copy()
            env["CLICOLOR_FORCE"] = "1"
            env["FORCE_COLOR"] = "1"
            proc = subprocess.run(
                [AGY_USAGE_BIN],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
                check=False,
            )
            out = proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout)
            self.finished_html.emit(ansi_to_html(out.strip() or "No output."))
        except Exception as exc:
            self.finished_html.emit(ansi_to_html(f"Error running agy-usage: {exc}"))


class AgyUsagePopup(QWidget):
    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.resize(1200, 420)
        self._worker: FullUsageWorker | None = None
        self.setStyleSheet(
            """
            QWidget {
                background-color: #18181b;
                color: #e4e4e7;
                border: 1px solid #3f3f46;
                border-radius: 8px;
            }
            QTextEdit {
                background-color: #18181b;
                border: none;
            }
            QPushButton {
                background-color: #27272a;
                color: #e4e4e7;
                border: 1px solid #3f3f46;
                border-radius: 4px;
                padding: 4px 12px;
            }
            QPushButton:hover {
                background-color: #3f3f46;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.text_view = QTextEdit(self)
        self.text_view.setReadOnly(True)
        self.text_view.setHtml(ansi_to_html("Loading agy-usage..."))
        layout.addWidget(self.text_view)

        refresh_btn = QPushButton("Refresh", self)
        refresh_btn.clicked.connect(self.load_usage)
        layout.addWidget(refresh_btn)

    def show_near_cursor(self) -> None:
        pos = QCursor.pos()
        screen = QApplication.screenAt(pos) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = min(max(pos.x() - self.width() // 2, avail.left() + 8), avail.right() - self.width() - 8)
            y = min(max(pos.y() - self.height() - 12, avail.top() + 8), avail.bottom() - self.height() - 8)
            self.move(x, y)
        self.show()
        self.raise_()
        self.activateWindow()
        self.load_usage()

    def load_usage(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.text_view.setHtml(ansi_to_html("Loading agy-usage..."))
        self._worker = FullUsageWorker()
        self._worker.finished_html.connect(self.text_view.setHtml)
        self._worker.start()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.hide()
        super().changeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(event)


class AgyUsageTray(QSystemTrayIcon):
    def __init__(self, interval_sec: int, high_budget_pct: float) -> None:
        super().__init__()
        self.high_budget_pct = high_budget_pct
        self._worker: UsageWorker | None = None
        self.popup = AgyUsagePopup()

        self.setIcon(render_tray_icon(0.0, self.high_budget_pct))
        self.setToolTip("agy-usage: loading...")

        self.menu = QMenu()
        self.header_action = QAction("Loading...", self.menu)
        self.header_action.setEnabled(False)
        self.menu.addAction(self.header_action)

        self.energy_action = QAction("", self.menu)
        self.energy_action.setEnabled(False)
        self.menu.addAction(self.energy_action)

        self.turns_action = QAction("", self.menu)
        self.turns_action.setEnabled(False)
        self.menu.addAction(self.turns_action)

        self.models_action = QAction("", self.menu)
        self.models_action.setEnabled(False)
        self.menu.addAction(self.models_action)

        self.menu.addSeparator()

        refresh_action = QAction("Refresh now", self.menu)
        refresh_action.triggered.connect(self.refresh)
        self.menu.addAction(refresh_action)

        quit_action = QAction("Quit", self.menu)
        quit_action.triggered.connect(QApplication.quit)
        self.menu.addAction(quit_action)

        self.setContextMenu(self.menu)
        self.activated.connect(self._on_activated)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(interval_sec * 1000)

        self.refresh()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            if self.popup.isVisible():
                self.popup.hide()
            else:
                self.popup.show_near_cursor()

    def refresh(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = UsageWorker()
        self._worker.finished_usage.connect(self._apply_usage)
        self._worker.start()

    def _apply_usage(self, usage: DailyUsage) -> None:
        if usage.error:
            self.setToolTip(f"agy-usage error: {usage.error}")
            self.header_action.setText(f"Error: {usage.error}")
            self.energy_action.setVisible(False)
            self.turns_action.setVisible(False)
            self.models_action.setVisible(False)
            return

        self.setIcon(render_tray_icon(usage.budget_pct, self.high_budget_pct))
        summary = (
            f"{usage.day}: {usage.budget_pct:.2f}% of 1.5C Paris budget\n"
            f"{usage.gco2eq:.2f} gCO2eq | {usage.wh:.2f} Wh | {usage.turns} turns"
        )
        self.setToolTip(summary)

        self.header_action.setText(
            f"{usage.day}  •  {usage.budget_pct:.2f}% of 1.5C Paris budget"
        )
        self.energy_action.setText(f"CO2eq: {usage.gco2eq:.2f} g  |  Energy: {usage.wh:.2f} Wh")
        self.energy_action.setVisible(True)

        ctx_part = f"  |  Avg ctx: {usage.ctx_per_turn}" if usage.ctx_per_turn else ""
        self.turns_action.setText(f"Turns: {usage.turns}{ctx_part}")
        self.turns_action.setVisible(True)

        if usage.models:
            self.models_action.setText(f"Models: {usage.models}")
            self.models_action.setVisible(True)
        else:
            self.models_action.setVisible(False)


def main() -> int:
    parser = argparse.ArgumentParser(description="System tray icon for daily agy-usage")
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Refresh interval in seconds (default: 60)",
    )
    parser.add_argument(
        "--high-budget-pct",
        type=float,
        default=DEFAULT_HIGH_BUDGET_PCT,
        help="Red threshold %% of 1.5C Paris daily budget (default: 5.0)",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, signal.SIG_DFL)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    tray = AgyUsageTray(interval_sec=args.interval, high_budget_pct=args.high_budget_pct)
    tray.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
