#!/usr/bin/env python3
"""Watches the allowlisted apps, scores each message when Return is pressed, and appends the badge to the ones that were really typed. Needs Accessibility permission; the kill switch is cmd+shift+escape."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import macos
from logic import (ALPHA, BADGE_TEXT, Baseline, KeyClass, Verdict,
                   load_baseline, score)

LOG_NAME = "compositions.jsonl"


@dataclass
class Composition:

    samples: List[Tuple[float, int]] = field(default_factory=list)
    keystrokes: int = 0
    badged: bool = False
    reconstructed: int = 0
    source: str = ""
    base_count: int = 0
    tainted: bool = False

    def reset(self, base_count: int = 0) -> None:
        self.samples.clear()
        self.keystrokes = 0
        self.badged = False
        self.reconstructed = 0
        self.source = ""
        self.base_count = base_count
        self.tainted = False


class Imprint:
    def __init__(self, baseline: Baseline, log_path: Path, dry_run: bool) -> None:
        self.baseline = baseline
        self.log_path = log_path
        self.dry_run = dry_run
        self.composition = Composition()
        self.current_app: Optional[str] = None
        self.tap = macos.Tap(self.on_key)


    def on_key(self, keycode: int, flags: int) -> bool:
        if keycode == macos.KEY_ESCAPE and (
            flags & macos.kCGEventFlagMaskCommand
            and flags & macos.kCGEventFlagMaskShift
        ):
            print("\n  Kill switch. Stopping.")
            self.tap.stop()
            import os

            os._exit(0)

        bundle_id = macos.frontmost_bundle_id()
        if bundle_id != self.current_app:
            self.current_app = bundle_id
            self.composition.reset()

        config = macos.APPS.get(bundle_id or "")
        if config is None:
            return False

        comp = self.composition
        is_trigger = keycode in config.trigger_keys and macos.is_bare(flags)

        key_class = macos.classify(keycode, flags)
        if macos.is_paste(keycode, flags):
            delta = macos.clipboard_length()
        elif key_class is KeyClass.CHARACTER:
            delta = 1
        elif key_class is KeyClass.DELETE:
            delta = -1
        else:
            delta = 0
        comp.reconstructed = max(0, comp.reconstructed + delta)

        ax_count = None if config.prefer_reconstruction else macos.char_count()
        if not comp.source:
            comp.source = "ax" if ax_count is not None else "reconstructed"

        if comp.source == "ax":
            count = (ax_count if ax_count is not None
                     else (comp.samples[-1][1] if comp.samples else 0))
        else:
            count = comp.reconstructed

        if is_trigger:
            threading.Thread(
                target=self.on_submit, args=(config, count), daemon=True
            ).start()
            return not self.dry_run

        if comp.samples and count < comp.samples[-1][1] - 1:
            comp.reset(base_count=count)
            comp.source = "ax" if ax_count is not None else "reconstructed"
            comp.reconstructed = count

        now = time.perf_counter()

        if not comp.samples:
            before = max(0, count - delta)
            comp.base_count = before
            comp.samples.append((now - 1e-6, before))

        if key_class in (KeyClass.CHARACTER, KeyClass.DELETE):
            comp.keystrokes += 1
        comp.samples.append((now, count))
        return False


    def on_submit(self, config: macos.AppConfig, count_at_trigger: Optional[int]) -> None:
        comp = self.composition

        now = time.perf_counter()

        final = count_at_trigger if count_at_trigger is not None else macos.char_count()
        samples = list(comp.samples)
        if final is not None:
            samples.append((now, final))

        if not samples:
            print(f"  (nothing to score in {config.name} -- Return passed "
                  f"through unchanged)")
            comp.reset()
            if not self.dry_run:
                macos.post_key(macos.KEY_RETURN)
            return

        added = max(0, (final if final is not None else 0) - comp.base_count)
        verdict = score(samples, comp.keystrokes, added, self.baseline)
        print("  " + verdict.line(self.baseline) + f"  [{comp.source}]")
        self.log(verdict, config)

        invalidated = comp.badged and (comp.tainted or not verdict.is_human)
        if comp.badged and not invalidated:
            print("    (already badged -- press Send)")
        elif comp.tainted and not comp.badged:
            print("    (not badged: this draft already failed once)")

        badged = comp.badged
        if verdict.is_human and not comp.badged and not comp.tainted \
                and not self.dry_run:
            self.inject(config, final or 0)
            badged = True

        if config.repost_trigger:
            if not self.dry_run:
                macos.post_key(macos.KEY_RETURN)
            comp.reset()
            return

        carried = comp.reconstructed
        tainted = comp.tainted or not verdict.is_human
        comp.reset(base_count=carried)
        comp.reconstructed = carried
        comp.badged = badged
        comp.tainted = tainted

    def inject(self, config: macos.AppConfig, before: int) -> None:
        if config.move_to_end:
            macos.post_key(macos.KEY_DOWN_ARROW, macos.kCGEventFlagMaskCommand)
            time.sleep(0.02)
        if config.prepend_newline:
            macos.post_key(macos.KEY_RETURN, macos.kCGEventFlagMaskShift)
            time.sleep(0.02)
        macos.type_text(BADGE_TEXT)

        if macos.char_count() is None:
            time.sleep(0.05)
        elif macos.wait_for_growth(before) is None:
            print("    (warning: field never grew -- badge may not have landed)")

    def log(self, verdict: Verdict, config: macos.AppConfig) -> None:
        record = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "app": config.name,
            "label": verdict.label,
            "reason": verdict.reason,
            "peak_chars_per_sec": round(verdict.peak_chars_per_sec, 3),
            "peak_wpm": round(verdict.peak_wpm, 1),
            "cutoff_wpm": (round(verdict.cutoff_wpm, 1)
                           if verdict.cutoff_wpm is not None else None),
            "p_value": verdict.p_value,
            "alpha": ALPHA,
            "keystrokes": verdict.n_keystrokes,
            "characters": verdict.n_characters,
            "windows_over_ceiling": verdict.n_over,
            "count_source": self.composition.source,
            "dry_run": self.dry_run,
        }
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")

    def run(self) -> None:
        self.tap.start()
        macos.Tap.run_forever()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--baseline", type=Path, default=Path("data/baseline.json"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="score and print, but never swallow Return or inject the badge",
    )
    args = ap.parse_args()

    if not args.baseline.exists():
        sys.exit(f"No baseline at {args.baseline}. Run: python training.py")
    baseline = load_baseline(args.baseline)

    if not macos.accessibility_granted():
        print("\n  Accessibility permission is needed to read the message field")
        print("  and to hold Return back while the badge is added.\n")
        macos.request_accessibility()
        print("  A system dialog should have appeared. Allow this terminal in")
        print("  System Settings -> Privacy & Security -> Accessibility, then")
        print("  QUIT AND REOPEN the terminal -- the grant only applies to")
        print("  processes started after it, so re-running here won't work.\n")
        sys.exit(1)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    app = Imprint(baseline, args.data_dir / LOG_NAME, args.dry_run)

    print()
    print("  ✋\U0001f3fc Running Imprint..."
          + (" (dry run)" if args.dry_run else ""))
    print()

    try:
        app.run()
    except macos.TapError as exc:
        sys.exit(f"  {exc}")
    except KeyboardInterrupt:
        print("\n  Stopped.")


if __name__ == "__main__":
    main()
