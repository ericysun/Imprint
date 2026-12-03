"""Windowing, the fitted Gumbel model, and the decision rule that tells typed text from pasted text. Pure Python and numpy with no OS dependencies, so it can be tested and replayed without an event tap."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

WINDOW_SECONDS = 1.0
STEP_SECONDS = 0.1

BLOCK_SECONDS = 10.0

CEILING_HEADROOM = 1.2

CHARS_PER_WORD = 5.0

BADGE_TEXT = "✋\U0001f3fc Verified Human by Imprint."

ALPHA = 0.001

ADAPT_TO_MESSAGE_LENGTH = True

MIN_CHARACTERS = 10


class KeyClass(str, Enum):

    CHARACTER = "character"
    DELETE = "delete"
    NAVIGATION = "navigation"
    MODIFIER = "modifier"
    RETURN = "return"
    OTHER = "other"


_DELTA = {
    KeyClass.CHARACTER: 1,
    KeyClass.DELETE: -1,
}


def char_delta(key_class: KeyClass) -> int:
    return _DELTA.get(key_class, 0)


def char_trajectory(
    events: Sequence[Tuple[float, str]]
) -> Tuple[np.ndarray, np.ndarray]:
    if not events:
        return np.empty(0), np.empty(0)

    ordered = sorted(events, key=lambda e: e[0])
    times = np.fromiter((t for t, _ in ordered), dtype=float, count=len(ordered))
    deltas = np.fromiter(
        (char_delta(KeyClass(k)) for _, k in ordered), dtype=float, count=len(ordered)
    )
    return times, np.cumsum(deltas)


def window_rates(
    times: np.ndarray,
    counts: np.ndarray,
    window_seconds: float = WINDOW_SECONDS,
    step_seconds: float = STEP_SECONDS,
) -> np.ndarray:
    if times.size == 0:
        return np.empty(0)

    t_ext = np.concatenate(([times[0] - 1e-9], times))
    c_ext = np.concatenate(([0.0], counts))

    if times[-1] - times[0] < window_seconds:
        starts = times[:1]
    else:
        starts = np.arange(times[0], times[-1] - window_seconds, step_seconds)
    if starts.size == 0:
        return np.empty(0)

    def count_at(t: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(t_ext, t, side="right") - 1
        return c_ext[np.clip(idx, 0, c_ext.size - 1)]

    return (count_at(starts + window_seconds) - count_at(starts)) / window_seconds


def block_maxima(
    times: np.ndarray,
    counts: np.ndarray,
    block_seconds: float = BLOCK_SECONDS,
    window_seconds: float = WINDOW_SECONDS,
    step_seconds: float = STEP_SECONDS,
) -> np.ndarray:
    if times.size == 0:
        return np.empty(0)

    out = []
    start = times[0]
    while start + block_seconds <= times[-1]:
        mask = (times >= start) & (times < start + block_seconds)
        if mask.sum() >= 2:
            rates = window_rates(
                times[mask], counts[mask], window_seconds, step_seconds
            )
            if rates.size:
                out.append(rates.max())
        start += block_seconds
    return np.asarray(out, dtype=float)


def to_wpm(chars_per_sec: float) -> float:
    return chars_per_sec * 60.0 / CHARS_PER_WORD


def gumbel_location_for(
    duration_seconds: float, loc: float, scale: float, block_seconds: float
) -> float:
    if duration_seconds <= block_seconds or block_seconds <= 0:
        return loc
    return loc + scale * math.log(duration_seconds / block_seconds)


def exceedance_probability(peak: float, loc: float, scale: float) -> float:
    if scale <= 0:
        return 1.0
    z = (peak - loc) / scale
    if z > 700:
        return 0.0
    return float(-np.expm1(-np.exp(-z)))


def rate_for_alpha(alpha: float, loc: float, scale: float) -> float:
    return loc - scale * math.log(-math.log(1.0 - alpha))


@dataclass(frozen=True)
class Baseline:
    ceiling_chars_per_sec: float
    window_seconds: float
    step_seconds: float
    recorded_at: str
    gumbel_loc: Optional[float] = None
    gumbel_scale: Optional[float] = None
    block_seconds: float = BLOCK_SECONDS
    n_blocks: int = 0

    @property
    def ceiling_wpm(self) -> float:
        return to_wpm(self.ceiling_chars_per_sec)

    @property
    def fitted(self) -> bool:
        return (self.gumbel_loc is not None and self.gumbel_scale is not None
                and self.gumbel_scale > 0)

    def cutoff_chars_per_sec(self, duration_seconds: float = 0.0) -> float:
        if not self.fitted:
            return self.ceiling_chars_per_sec
        loc = self.gumbel_loc
        if ADAPT_TO_MESSAGE_LENGTH:
            loc = gumbel_location_for(duration_seconds, loc,
                                      self.gumbel_scale, self.block_seconds)
        return rate_for_alpha(ALPHA, loc, self.gumbel_scale)


def load_baseline(path: Path) -> Baseline:
    data = json.loads(Path(path).read_text())
    window = float(data["window_seconds"])
    step = float(data["step_seconds"])
    if (window, step) != (WINDOW_SECONDS, STEP_SECONDS):
        raise ValueError(
            f"{path} was fitted with window={window}s step={step}s but this "
            f"build computes window={WINDOW_SECONDS}s step={STEP_SECONDS}s. "
            f"Refit with: python training.py --refit"
        )
    gumbel = (data.get("tail") or {}).get("gumbel") or {}
    return Baseline(
        ceiling_chars_per_sec=float(data["ceiling_chars_per_sec"]),
        window_seconds=window,
        step_seconds=step,
        recorded_at=str(data.get("recorded_at", "unknown")),
        gumbel_loc=(float(gumbel["loc"]) if "loc" in gumbel else None),
        gumbel_scale=(float(gumbel["scale"]) if "scale" in gumbel else None),
        block_seconds=float(gumbel.get("block_seconds", BLOCK_SECONDS)),
        n_blocks=int(gumbel.get("n_blocks", 0)),
    )


@dataclass(frozen=True)
class Verdict:
    is_human: bool
    reason: str
    peak_chars_per_sec: float
    n_over: int
    n_keystrokes: int
    n_characters: int
    p_value: Optional[float] = None
    cutoff_chars_per_sec: Optional[float] = None

    @property
    def label(self) -> str:
        return "HUMAN" if self.is_human else "AI"

    @property
    def peak_wpm(self) -> float:
        return to_wpm(self.peak_chars_per_sec)

    @property
    def cutoff_wpm(self) -> Optional[float]:
        if self.cutoff_chars_per_sec is None:
            return None
        return to_wpm(self.cutoff_chars_per_sec)

    def line(self, baseline: Baseline) -> str:
        cutoff = (f"/{self.cutoff_wpm:.0f}" if self.cutoff_wpm is not None
                  else "")
        if self.p_value is None:
            test = ("p     --  (not tested)" if baseline.fitted
                    else "p     --  (unfitted)")
        else:
            shown = ("<1e-300" if self.p_value == 0.0
                     else f"{self.p_value:.3g}")
            test = f"p {shown:>8} vs a {ALPHA:g}"
        return (
            f"{self.label:<6}"
            f" peak {self.peak_wpm:4.0f}{cutoff} wpm"
            f"   {test}"
            f"   {self.n_keystrokes} keys / {self.n_characters} chars"
            f"   {self.reason}"
        )


def score(
    samples: Sequence[Tuple[float, int]],
    n_keystrokes: int,
    n_characters: int,
    baseline: Baseline,
) -> Verdict:

    if n_characters < MIN_CHARACTERS:
        return Verdict(True, "too short to judge", 0.0, 0,
                       n_keystrokes, n_characters)

    times = np.fromiter((t for t, _ in samples), dtype=float, count=len(samples))
    counts = np.fromiter((c for _, c in samples), dtype=float, count=len(samples))
    rates = window_rates(times, counts, baseline.window_seconds,
                         baseline.step_seconds)

    peak = float(rates.max()) if rates.size else 0.0
    duration = float(times[-1] - times[0]) if times.size >= 2 else 0.0

    p_value: Optional[float] = None
    if baseline.fitted:
        loc = baseline.gumbel_loc
        if ADAPT_TO_MESSAGE_LENGTH:
            loc = gumbel_location_for(duration, loc, baseline.gumbel_scale,
                                      baseline.block_seconds)
        p_value = exceedance_probability(peak, loc, baseline.gumbel_scale)
        cutoff = rate_for_alpha(ALPHA, loc, baseline.gumbel_scale)
        failed, why = p_value < ALPHA, "rate implausibly fast"
    else:
        cutoff = baseline.ceiling_chars_per_sec
        failed, why = peak > cutoff, "rate above ceiling"

    n_over = int((rates > cutoff).sum()) if rates.size else 0

    def verdict(ok: bool, reason: str) -> Verdict:
        return Verdict(ok, reason, peak, n_over, n_keystrokes,
                       n_characters, p_value, cutoff)

    if failed:
        return verdict(False, why)
    return verdict(True, "")
