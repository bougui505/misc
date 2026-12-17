#!/usr/bin/env python3
"""Estimate CO2eq emissions from local Antigravity (`agy`) transcript logs.

Scans `~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl`
for `PLANNER_RESPONSE` entries, aggregates token counts by model (and optionally
by date), and converts them to estimated energy (kWh) and CO2eq (g / kg).

Note: Exact per-model energy-per-token figures are not published by providers.
Default factors are order-of-magnitude estimates based on public LLM inference
benchmarks and can be overridden via CLI flags.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys


# Estimated energy in Wh per 1,000,000 output tokens by model tier.
# Prefill (input) is typically ~4x cheaper per token than decode (output);
# KV-cache reads are ~10x cheaper than uncached input.
DEFAULT_OUTPUT_WH_PER_M = {
    "lite": 100.0,
    "flash": 150.0,
    "hydrogen": 300.0,
    "medium": 400.0,
    "pro": 600.0,
    "high": 700.0,
    "ultra": 800.0,
}
FALLBACK_OUTPUT_WH_PER_M = 400.0
INPUT_TO_OUTPUT_RATIO = 0.25
CACHE_TO_INPUT_RATIO = 0.10

# Default grid carbon intensity in gCO2eq / kWh (approx. global/cloud average).
DEFAULT_CARBON_INTENSITY_G_PER_KWH = 350.0


@dataclass
class UsageStats:
    turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    def add(self, inp: int, cache: int, out: int) -> None:
        self.turns += 1
        self.input_tokens += inp
        self.cache_read_tokens += cache
        self.output_tokens += out


def output_wh_per_million(model: str) -> float:
    """Return estimated Wh per 1M output tokens for a given model name."""
    lower = model.lower()
    for keyword, wh in DEFAULT_OUTPUT_WH_PER_M.items():
        if keyword in lower:
            return wh
    return FALLBACK_OUTPUT_WH_PER_M


def estimate_wh(stats: UsageStats, model: str) -> float:
    """Estimate total energy consumption in Wh for a model's usage."""
    out_wh_m = output_wh_per_million(model)
    in_wh_m = out_wh_m * INPUT_TO_OUTPUT_RATIO
    cache_wh_m = in_wh_m * CACHE_TO_INPUT_RATIO

    return (
        (stats.output_tokens / 1_000_000) * out_wh_m
        + (stats.input_tokens / 1_000_000) * in_wh_m
        + (stats.cache_read_tokens / 1_000_000) * cache_wh_m
    )


def scan_transcripts(
    brain_dir: Path,
    since: str | None = None,
    until: str | None = None,
) -> tuple[dict[str, UsageStats], dict[str, dict[str, UsageStats]], int]:
    """Scan all transcript.jsonl files under brain_dir."""
    by_model: dict[str, UsageStats] = defaultdict(UsageStats)
    by_date_model: dict[str, dict[str, UsageStats]] = defaultdict(
        lambda: defaultdict(UsageStats)
    )
    files_scanned = 0

    if not brain_dir.exists():
        return by_model, by_date_model, files_scanned

    for transcript in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
        files_scanned += 1
        with transcript.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if entry.get("type") != "PLANNER_RESPONSE":
                    continue

                created_at = str(entry.get("created_at", ""))
                date_str = created_at[:10] if len(created_at) >= 10 else "unknown"

                if since and date_str != "unknown" and date_str < since:
                    continue
                if until and date_str != "unknown" and date_str > until:
                    continue

                model = str(entry.get("model") or "").strip()
                if not model or model == "unknown":
                    continue
                inp = int(entry.get("input_tokens") or 0)
                cache = int(entry.get("cache_read_tokens") or 0)
                out = int(entry.get("output_tokens") or 0)
                if inp == 0 and cache == 0 and out == 0:
                    continue

                by_model[model].add(inp, cache, out)
                by_date_model[date_str][model].add(inp, cache, out)

    return by_model, by_date_model, files_scanned


# Everyday energy equivalents (in Wh)
SMARTPHONE_CHARGE_WH = 15.0  # ~15 Wh per full smartphone charge
LED_BULB_10W_HOUR_WH = 10.0  # 10W LED bulb for 1 hour
LAPTOP_HOUR_WH = 30.0        # Typical laptop for 1 hour
KETTLE_BOIL_1L_WH = 100.0    # Boiling ~1 L of water in an electric kettle


# Everyday CO2eq equivalents (in gCO2eq)
GAS_CAR_KM_GCO2 = 120.0      # ~120 gCO2eq per km in an average gasoline passenger car
EV_CAR_KM_GCO2 = 45.0        # ~45 gCO2eq per km in an electric passenger car
VIDEO_STREAM_HOUR_GCO2 = 36.0  # ~36 gCO2eq per hour of HD video streaming
EMAIL_GCO2 = 4.0             # ~4 gCO2eq per standard email

# 1.5C Paris Agreement / IPCC per-person sustainable carbon budget (~2.0 tCO2eq/year)
PARIS_15C_ANNUAL_KG = 2000.0
PARIS_15C_DAILY_G = (PARIS_15C_ANNUAL_KG * 1000.0) / 365.0


def format_equivalents(wh: float) -> dict[str, float]:
    """Return everyday usage equivalents for a given energy in Wh."""
    return {
        "smartphone_charges": wh / SMARTPHONE_CHARGE_WH,
        "led_bulb_10w_hours": wh / LED_BULB_10W_HOUR_WH,
        "laptop_hours": wh / LAPTOP_HOUR_WH,
        "kettle_boils_1l": wh / KETTLE_BOIL_1L_WH,
    }


def format_co2_equivalents(gco2: float) -> dict[str, float]:
    """Return everyday CO2eq equivalents for a given mass in gCO2eq."""
    return {
        "gas_car_km": gco2 / GAS_CAR_KM_GCO2,
        "ev_car_km": gco2 / EV_CAR_KM_GCO2,
        "video_stream_hours": gco2 / VIDEO_STREAM_HOUR_GCO2,
        "emails": gco2 / EMAIL_GCO2,
    }


def format_int(n: int) -> str:
    return f"{n:,}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate CO2eq emissions from local agy transcript logs."
    )
    parser.add_argument(
        "--brain-dir",
        type=Path,
        default=Path.home() / ".gemini" / "antigravity-cli" / "brain",
        help="Path to agy brain directory (default: ~/.gemini/antigravity-cli/brain)",
    )
    parser.add_argument(
        "--carbon-intensity",
        type=float,
        default=DEFAULT_CARBON_INTENSITY_G_PER_KWH,
        help=f"Grid carbon intensity in gCO2eq/kWh (default: {DEFAULT_CARBON_INTENSITY_G_PER_KWH})",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only include turns on or after YYYY-MM-DD",
    )
    parser.add_argument(
        "--until",
        type=str,
        default=None,
        help="Only include turns on or before YYYY-MM-DD",
    )
    parser.add_argument(
        "--last-week",
        action="store_true",
        help="Only include turns from the last 7 days",
    )
    parser.add_argument(
        "--by-date",
        action="store_true",
        help="Also print daily breakdown",
    )
    parser.add_argument(
        "--high-multiplier",
        type=float,
        default=1.5,
        help="Flag days in --by-date with Wh >= multiplier * historical daily avg (default: 1.5)",
    )
    parser.add_argument(
        "--high-wh",
        type=float,
        default=None,
        help="Flag days in --by-date with Wh >= this explicit threshold (overrides --high-multiplier)",
    )
    parser.add_argument(
        "--high-budget-pct",
        type=float,
        default=5.0,
        help="Flag days in --by-date with >= this %% of the 1.5C Paris daily budget (default: 5.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )
    args = parser.parse_args()

    since = args.since
    if args.last_week and not since:
        since = (date.today() - timedelta(days=7)).isoformat()

    by_model, by_date_model, files_scanned = scan_transcripts(
        args.brain_dir, since=since, until=args.until
    )
    is_filtered = bool(since or args.until)
    if is_filtered:
        _, all_by_date_model, _ = scan_transcripts(args.brain_dir)
    else:
        all_by_date_model = by_date_model

    if files_scanned == 0:
        print(f"No transcript.jsonl files found under {args.brain_dir}", file=sys.stderr)
        return 1

    total_wh = 0.0
    total_stats = UsageStats()
    model_rows = []

    for model, stats in sorted(by_model.items()):
        wh = estimate_wh(stats, model)
        gco2 = (wh / 1000.0) * args.carbon_intensity
        total_wh += wh
        total_stats.turns += stats.turns
        total_stats.input_tokens += stats.input_tokens
        total_stats.cache_read_tokens += stats.cache_read_tokens
        total_stats.output_tokens += stats.output_tokens
        model_rows.append(
            {
                "model": model,
                "turns": stats.turns,
                "input_tokens": stats.input_tokens,
                "cache_read_tokens": stats.cache_read_tokens,
                "output_tokens": stats.output_tokens,
                "energy_wh": round(wh, 4),
                "co2eq_g": round(gco2, 4),
            }
        )

    total_kwh = total_wh / 1000.0
    total_gco2 = total_kwh * args.carbon_intensity
    equivalents = format_equivalents(total_wh)
    co2_equivalents = format_co2_equivalents(total_gco2)

    active_days = len([d for d in by_date_model if d != "unknown"]) or 1
    daily_avg_wh = total_wh / active_days
    daily_avg_gco2 = total_gco2 / active_days

    all_active_days = len([d for d in all_by_date_model if d != "unknown"]) or 1
    all_total_wh = sum(
        estimate_wh(st, m)
        for day_models in all_by_date_model.values()
        for m, st in day_models.items()
    )
    hist_daily_avg_wh = all_total_wh / all_active_days
    hist_daily_avg_gco2 = (hist_daily_avg_wh / 1000.0) * args.carbon_intensity

    if args.json:
        payload = {
            "files_scanned": files_scanned,
            "carbon_intensity_g_per_kwh": args.carbon_intensity,
            "total": {
                "turns": total_stats.turns,
                "input_tokens": total_stats.input_tokens,
                "cache_read_tokens": total_stats.cache_read_tokens,
                "output_tokens": total_stats.output_tokens,
                "energy_wh": round(total_wh, 4),
                "energy_kwh": round(total_kwh, 6),
                "co2eq_g": round(total_gco2, 4),
                "co2eq_kg": round(total_gco2 / 1000.0, 6),
            },
            "everyday_equivalents": {
                k: round(v, 3) for k, v in equivalents.items()
            },
            "co2_equivalents": {
                k: round(v, 3) for k, v in co2_equivalents.items()
            },
            "averages": {
                "active_days": active_days,
                "daily_avg_wh": round(daily_avg_wh, 4),
                "daily_avg_co2eq_g": round(daily_avg_gco2, 4),
                "historical_active_days": all_active_days,
                "historical_daily_avg_wh": round(hist_daily_avg_wh, 4),
                "historical_daily_avg_co2eq_g": round(hist_daily_avg_gco2, 4),
                "paris_15c_daily_budget_g": round(PARIS_15C_DAILY_G, 2),
                "pct_of_paris_15c_daily_budget": round((daily_avg_gco2 / PARIS_15C_DAILY_G) * 100.0, 4),
            },
            "by_model": model_rows,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Scanned {files_scanned} conversation(s) in {args.brain_dir}")
    print(f"Carbon intensity: {args.carbon_intensity:.1f} gCO2eq/kWh\n")

    header = (
        f"{'Model':<28} {'Turns':>7} {'Input':>12} {'CacheRead':>12} "
        f"{'Output':>10} {'Wh':>9} {'gCO2eq':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in model_rows:
        print(
            f"{row['model']:<28} "
            f"{format_int(row['turns']):>7} "
            f"{format_int(row['input_tokens']):>12} "
            f"{format_int(row['cache_read_tokens']):>12} "
            f"{format_int(row['output_tokens']):>10} "
            f"{row['energy_wh']:>9.2f} "
            f"{row['co2eq_g']:>9.2f}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<28} "
        f"{format_int(total_stats.turns):>7} "
        f"{format_int(total_stats.input_tokens):>12} "
        f"{format_int(total_stats.cache_read_tokens):>12} "
        f"{format_int(total_stats.output_tokens):>10} "
        f"{total_wh:>9.2f} "
        f"{total_gco2:>9.2f}"
    )
    print(
        f"\nTotal: {total_kwh:.4f} kWh | {total_gco2:.2f} gCO2eq "
        f"({total_gco2 / 1000.0:.4f} kgCO2eq)"
    )
    print("\nEveryday energy equivalents:")
    print(f"  ~{equivalents['smartphone_charges']:.2f} smartphone charges (15 Wh each)")
    print(f"  ~{equivalents['led_bulb_10w_hours']:.2f} hours of a 10W LED bulb")
    print(f"  ~{equivalents['laptop_hours']:.2f} hours of laptop use (30 W)")
    print(f"  ~{equivalents['kettle_boils_1l']:.2f} electric kettle boils (1 L, 100 Wh)")

    print("\nEveryday CO2eq equivalents:")
    print(f"  ~{co2_equivalents['gas_car_km']:.3f} km driven in a gasoline passenger car (120 gCO2eq/km)")
    print(f"  ~{co2_equivalents['ev_car_km']:.3f} km driven in an electric passenger car (45 gCO2eq/km)")
    print(f"  ~{co2_equivalents['video_stream_hours']:.2f} hours of HD video streaming (36 gCO2eq/h)")
    print(f"  ~{co2_equivalents['emails']:.2f} standard emails (4 gCO2eq each)")

    print("\nAverage usage comparison:")
    print(
        f"  Your daily avg ({active_days} active day(s)): "
        f"{daily_avg_wh:.2f} Wh/day ({daily_avg_gco2:.2f} gCO2eq/day)"
    )
    if is_filtered and hist_daily_avg_wh > 0:
        pct_hist = (daily_avg_wh / hist_daily_avg_wh) * 100.0
        print(
            f"  Your all-time avg ({all_active_days} active day(s)): "
            f"{hist_daily_avg_wh:.2f} Wh/day ({pct_hist:.0f}% of historical avg)"
        )
    pct_budget = (daily_avg_gco2 / PARIS_15C_DAILY_G) * 100.0
    print(
        f"  1.5C Paris per-person budget: {PARIS_15C_DAILY_G:.2f} gCO2eq/day "
        f"(~{PARIS_15C_ANNUAL_KG / 1000.0:.1f} tCO2eq/yr) -> your daily avg is {pct_budget:.3f}%"
    )

    if args.by_date and by_date_model:
        use_color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
        green = "\033[32m" if use_color else ""
        orange = "\033[33m" if use_color else ""
        red = "\033[31m" if use_color else ""
        reset = "\033[0m" if use_color else ""

        if args.high_wh is not None:
            print(
                f"\nDaily breakdown (green < {args.high_wh * 0.5:.2f} Wh, "
                f"orange {args.high_wh * 0.5:.2f}–{args.high_wh:.2f} Wh, "
                f"red >= {args.high_wh:.2f} Wh):"
            )
        else:
            print(
                f"\nDaily breakdown (green < {args.high_budget_pct * 0.5:.1f}%, "
                f"orange {args.high_budget_pct * 0.5:.1f}%–{args.high_budget_pct:.1f}%, "
                f"red >= {args.high_budget_pct:.1f}% of 1.5C Paris budget [{PARIS_15C_DAILY_G:.2f} gCO2eq/day]):"
            )
        for date_str in sorted(by_date_model):
            day_wh = sum(
                estimate_wh(st, m) for m, st in by_date_model[date_str].items()
            )
            day_g = (day_wh / 1000.0) * args.carbon_intensity
            day_turns = sum(st.turns for st in by_date_model[date_str].values())
            day_ctx_tokens = sum(
                st.input_tokens + st.cache_read_tokens
                for st in by_date_model[date_str].values()
            )
            avg_ctx_k = (day_ctx_tokens / day_turns / 1000.0) if day_turns else 0.0
            main_model = max(
                by_date_model[date_str],
                key=lambda m: estimate_wh(by_date_model[date_str][m], m),
            )
            pct_budget = (day_g / PARIS_15C_DAILY_G) * 100.0
            if args.high_wh is not None:
                if day_wh >= args.high_wh:
                    color = red
                elif day_wh >= args.high_wh * 0.5:
                    color = orange
                else:
                    color = green
            else:
                if pct_budget >= args.high_budget_pct:
                    color = red
                elif pct_budget >= args.high_budget_pct * 0.5:
                    color = orange
                else:
                    color = green
            print(
                f"  {date_str}: {day_turns:>4} turns | {day_wh:>7.2f} Wh | "
                f"{day_g:>7.2f} gCO2eq | {color}{pct_budget:>6.2f}% budget{reset} | "
                f"{avg_ctx_k:>5.1f}k ctx/turn | {main_model}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
