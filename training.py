#!/usr/bin/env python3
"""Records a few minutes of your typing and fits the Gumbel model of your peak speed that the detector loads. Needs Input Monitoring permission; only the class of each keypress is stored, never which key it was."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
from pynput import keyboard
from scipy import stats

from logic import (
    ALPHA,
    BLOCK_SECONDS,
    CEILING_HEADROOM,
    STEP_SECONDS,
    WINDOW_SECONDS,
    KeyClass,
    block_maxima,
    char_trajectory,
    rate_for_alpha,
    to_wpm,
    window_rates,
)

RAW_NAME = "enrollment_raw.jsonl"
BASELINE_NAME = "baseline.json"

MIN_KEYSTROKES = 400
MIN_WINDOWS = 200


def _keys(*names: str) -> frozenset:
    return frozenset(
        k for k in (getattr(keyboard.Key, n, None) for n in names) if k is not None
    )


MODIFIERS = _keys(
    "shift", "shift_l", "shift_r",
    "ctrl", "ctrl_l", "ctrl_r",
    "cmd", "cmd_l", "cmd_r",
    "alt", "alt_l", "alt_r",
    "caps_lock",
)
CMDLIKE = _keys(
    "ctrl", "ctrl_l", "ctrl_r",
    "cmd", "cmd_l", "cmd_r",
    "alt", "alt_l", "alt_r",
)
NAVIGATION = _keys(
    "left", "right", "up", "down", "home", "end", "page_up", "page_down"
)
DELETES = _keys("backspace", "delete")
CHARACTER_KEYS = _keys("space", "tab", "enter")


def classify(key, shortcut_held: bool) -> KeyClass:
    if key in DELETES:
        return KeyClass.DELETE
    if key in MODIFIERS:
        return KeyClass.MODIFIER
    if key in NAVIGATION:
        return KeyClass.NAVIGATION
    if shortcut_held:
        return KeyClass.OTHER
    if key in CHARACTER_KEYS:
        return KeyClass.CHARACTER
    char = getattr(key, "char", None)
    if char is not None and char.isprintable():
        return KeyClass.CHARACTER
    return KeyClass.OTHER


def record(duration_seconds: float) -> List[Tuple[float, str]]:
    events: List[Tuple[float, str]] = []
    held = set()

    def on_press(key):
        now = time.perf_counter()
        if key in CMDLIKE:
            held.add(key)
        events.append((now, classify(key, bool(held)).value))

    def on_release(key):
        held.discard(key)

    print("Recording. Type naturally in any app -- prose, chat, notes, email.")
    print("Pauses are fine and expected; don't perform for the recorder.\n")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    if not listener.running:
        sys.exit("Could not start the keyboard listener. Grant Input Monitoring "
                 "permission to this terminal and try again.")

    start = time.perf_counter()
    try:
        while True:
            remaining = duration_seconds - (time.perf_counter() - start)
            if remaining <= 0:
                break
            chars = sum(1 for _, k in events if k == KeyClass.CHARACTER.value)
            print(
                f"\r  {int(remaining) // 60}:{int(remaining) % 60:02d} remaining"
                f"   {len(events)} keystrokes   {chars} characters    ",
                end="",
                flush=True,
            )
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n  Stopped early.")
    finally:
        listener.stop()

    print(f"\r  Done. {len(events)} keystrokes recorded." + " " * 30)
    return events


def fit(rates: np.ndarray, maxima: np.ndarray) -> dict:
    out: dict = {
        "empirical": {
            "p50": float(np.percentile(rates, 50)),
            "p95": float(np.percentile(rates, 95)),
            "p99": float(np.percentile(rates, 99)),
            "p999": float(np.percentile(rates, 99.9)),
            "max": float(rates.max()),
        },
        "gpd": None,
        "gumbel": None,
    }

    threshold = float(np.percentile(rates, 95))
    excess = rates[rates > threshold] - threshold
    if excess.size >= 20:
        shape, _, scale = stats.genpareto.fit(excess, floc=0)
        zeta = excess.size / rates.size
        q = 1.0 - (1e-3 / zeta)
        if 0.0 < q < 1.0:
            out["gpd"] = {
                "threshold": threshold,
                "shape": float(shape),
                "scale": float(scale),
                "n_exceedances": int(excess.size),
                "p999": float(
                    threshold + stats.genpareto.ppf(q, shape, loc=0, scale=scale)
                ),
            }

    if maxima.size >= 8:
        loc, scale = stats.gumbel_r.fit(maxima)
        out["gumbel"] = {
            "block_seconds": BLOCK_SECONDS,
            "n_blocks": int(maxima.size),
            "loc": float(loc),
            "scale": float(scale),
            "block_p99": float(stats.gumbel_r.ppf(0.99, loc, scale)),
        }

    return out


def build_baseline(
    events: List[Tuple[float, str]], window_s: float, step_s: float
) -> dict:
    times, counts = char_trajectory(events)
    if times.size < 2:
        sys.exit("Not enough keystrokes to fit anything.")

    rates = window_rates(times, counts, window_s, step_s)
    if rates.size == 0:
        sys.exit(
            f"Recording is shorter than one {window_s}s window. Record longer."
        )

    maxima = block_maxima(times, counts, BLOCK_SECONDS, window_s, step_s)
    tail = fit(rates, maxima)

    n_chars = sum(1 for _, k in events if k == KeyClass.CHARACTER.value)
    n_deletes = sum(1 for _, k in events if k == KeyClass.DELETE.value)
    duration = float(times[-1] - times[0])
    observed_max = tail["empirical"]["max"]

    return {
        "schema": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ceiling_chars_per_sec": observed_max * CEILING_HEADROOM,
        "ceiling_wpm": to_wpm(observed_max * CEILING_HEADROOM),
        "ceiling_basis": f"observed max x {CEILING_HEADROOM}",
        "window_seconds": window_s,
        "step_seconds": step_s,
        "tail": tail,
        "session": {
            "duration_seconds": duration,
            "n_keystrokes": len(events),
            "n_characters": n_chars,
            "n_deletes": n_deletes,
            "n_windows": int(rates.size),
            "deletion_rate": (n_deletes / n_chars) if n_chars else 0.0,
            "mean_chars_per_sec": (n_chars / duration) if duration else 0.0,
        },
    }


def report(baseline: dict) -> None:
    s = baseline["session"]
    t = baseline["tail"]
    e = t["empirical"]

    print("\n" + "=" * 58)
    print("  TYPING BASELINE")
    print("=" * 58)
    print(f"  duration          {s['duration_seconds'] / 60:.1f} min")
    print(f"  keystrokes        {s['n_keystrokes']}")
    print(f"  characters        {s['n_characters']}")
    print(f"  deletion rate     {s['deletion_rate']:.1%}")
    print(f"  windows           {s['n_windows']}")
    print(f"  sustained speed   {to_wpm(s['mean_chars_per_sec']):.0f} wpm")
    print()
    print("  Peak window rate (chars/sec, and wpm):")
    for label, key in (("median", "p50"), ("95th", "p95"), ("99th", "p99"),
                       ("99.9th", "p999"), ("max", "max")):
        print(f"    {label:<8} {e[key]:7.2f}   {to_wpm(e[key]):7.0f} wpm")
    print()
    if t["gpd"]:
        g = t["gpd"]
        print(f"    GPD p99.9    {g['p999']:7.2f}   {to_wpm(g['p999']):7.0f} wpm"
              f"   (shape {g['shape']:+.3f}, n={g['n_exceedances']})")
    else:
        print("    GPD          not fitted (too few exceedances)")
    if t["gumbel"]:
        g = t["gumbel"]
        print(f"    Gumbel p99   {g['block_p99']:7.2f}   "
              f"{to_wpm(g['block_p99']):7.0f} wpm   (n={g['n_blocks']} blocks)")
    else:
        print("    Gumbel       not fitted (too few blocks)")
    print()
    if t["gumbel"]:
        g = t["gumbel"]
        cut = rate_for_alpha(ALPHA, g["loc"], g["scale"])
        print(f"  DECISION RULE     reject when p < alpha = {ALPHA:g}")
        print(f"    fitted Gumbel   loc {g['loc']:.3f}  scale {g['scale']:.3f}"
              f"  on {g['n_blocks']} blocks of {g['block_seconds']:.0f}s")
        print(f"    cutoff          {cut:.2f} chars/sec  =  {to_wpm(cut):.0f}"
              f" wpm   (for a {g['block_seconds']:.0f}s message)")
        print( "                    longer messages get a higher cutoff:"
               " loc + scale*ln(T/block)")
    else:
        print("  DECISION RULE     no Gumbel fit -- detection falls back to")
        print(f"                    the flat ceiling"
              f" {baseline['ceiling_chars_per_sec']:.2f} chars/sec")
    print()
    print(f"  (unused) ceiling  {baseline['ceiling_chars_per_sec']:.2f}"
          f" chars/sec = {baseline['ceiling_wpm']:.0f} wpm"
          f"  -- {baseline['ceiling_basis']}")
    print("=" * 58)

    warnings = []
    if s["n_keystrokes"] < MIN_KEYSTROKES:
        warnings.append(
            f"only {s['n_keystrokes']} keystrokes (want {MIN_KEYSTROKES}+) -- "
            "record a longer session"
        )
    if s["n_windows"] < MIN_WINDOWS:
        warnings.append(f"only {s['n_windows']} windows (want {MIN_WINDOWS}+)")
    if s["mean_chars_per_sec"] < 0.5:
        warnings.append("very low sustained rate -- did you stop typing?")
    for w in warnings:
        print(f"  WARNING: {w}")
    if warnings:
        print()


def load_raw(path: Path) -> List[Tuple[float, str]]:
    events = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                events.append((rec["t"], rec["k"]))
    return events


def save_raw(path: Path, events: List[Tuple[float, str]]) -> None:
    with path.open("w") as fh:
        for t, k in events:
            fh.write(json.dumps({"t": round(t, 6), "k": k}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=5.0,
                    help="length of the recording session (default 5)")
    ap.add_argument("--refit", action="store_true",
                    help="refit the existing recording instead of recording again")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--window", type=float, default=WINDOW_SECONDS)
    ap.add_argument("--step", type=float, default=STEP_SECONDS)
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.data_dir / RAW_NAME
    baseline_path = args.data_dir / BASELINE_NAME

    if args.refit:
        if not raw_path.exists():
            sys.exit(f"No recording at {raw_path}. Run without --refit first.")
        events = load_raw(raw_path)
        print(f"Refitting {len(events)} keystrokes from {raw_path}")
    else:
        print("\n  Only the class of each keypress is recorded (character,")
        print("  delete, navigation, modifier) -- never which key it was.\n")
        events = record(args.minutes * 60.0)
        if not events:
            sys.exit("No keystrokes captured. Check Input Monitoring permission.")
        save_raw(raw_path, events)
        print(f"  Raw recording -> {raw_path}")

    baseline = build_baseline(events, args.window, args.step)
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n")
    report(baseline)
    print(f"  Baseline -> {baseline_path}\n")


if __name__ == "__main__":
    main()
