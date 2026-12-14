"""Clock parsing and itinerary display with explicit day-boundary behavior."""
from __future__ import annotations


def parse_clock_minutes(hhmm: str) -> int:
    parts = hhmm.split(":")
    if len(parts) != 2 or any(len(p) != 2 or not p.isdigit() for p in parts):
        raise ValueError(f"Invalid time: {hhmm!r}")
    hour, minute = map(int, parts)
    if not (0 <= hour <= 24 and 0 <= minute <= 59) or (hour == 24 and minute):
        raise ValueError(f"Invalid time: {hhmm!r}")
    return hour * 60 + minute


def format_minutes(value: int) -> str:
    return f"{value // 60:02d}:{value % 60:02d}"


def format_clock(value: int, *, next_day_label: bool = False) -> str:
    """Display clock time modulo 24 hours, optionally marking overnight travel."""
    prefix = "次日+" if next_day_label and value >= 1440 else ""
    return f"{prefix}{value // 60 % 24:02d}:{value % 60:02d}"
