"""Optional limits for shared hosting. Both are off (unlimited, normal speed) unless set in the environment."""

from __future__ import annotations

import os


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def max_train_seconds() -> float:
    """A run pauses itself after this long without being restarted, so a forgotten tab stops using the CPU."""
    return _env_float("LEARNSCOPE_MAX_TRAIN_SECONDS", float("inf"))


def refresh_seconds(base: float) -> float:
    """UI redraw interval, stretched by LEARNSCOPE_UI_SLOWDOWN on small servers."""
    return base * _env_float("LEARNSCOPE_UI_SLOWDOWN", 1.0)
