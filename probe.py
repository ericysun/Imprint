#!/usr/bin/env python3
"""Diagnostic that prints what the Accessibility API exposes in the focused text field. Run it to find out whether a new app reports a character count before adding it to the table in macos.py."""

from __future__ import annotations

import sys

from ApplicationServices import (
    AXUIElementCopyAttributeNames,
    AXUIElementCopyAttributeValue,
    AXUIElementCreateApplication,
    AXUIElementCreateSystemWide,
    AXUIElementSetMessagingTimeout,
    kAXFocusedUIElementAttribute,
    kAXNumberOfCharactersAttribute,
    kAXRoleAttribute,
    kAXSelectedTextRangeAttribute,
    kAXSubroleAttribute,
    kAXValueAttribute,
)
from AppKit import NSWorkspace
from Quartz import CFRunLoopRunInMode, kCFRunLoopDefaultMode

import macos

TIMEOUTS = (0.05, 0.25, 1.0)


def pump(seconds: float) -> None:
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, seconds, False)


def attr(element, name):
    if element is None:
        return False, None
    err, value = AXUIElementCopyAttributeValue(element, name, None)
    return err == 0, value


def focused_via_system(timeout):
    el = AXUIElementCreateSystemWide()
    AXUIElementSetMessagingTimeout(el, timeout)
    ok, focused = attr(el, kAXFocusedUIElementAttribute)
    return focused if ok else None


def focused_via_app(pid, timeout):
    if pid is None:
        return None
    el = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(el, timeout)
    ok, focused = attr(el, kAXFocusedUIElementAttribute)
    return focused if ok else None


def describe(element):
    ok_role, role = attr(element, kAXRoleAttribute)
    ok_sub, subrole = attr(element, kAXSubroleAttribute)
    ok_n, count = attr(element, kAXNumberOfCharactersAttribute)
    ok_r, rng = attr(element, kAXSelectedTextRangeAttribute)

    direct = int(count) if ok_n and count is not None else None
    ok_v, value = attr(element, kAXValueAttribute)
    measured = len(str(value)) if ok_v and value is not None else None

    return {
        "role": str(role) if ok_role and role else "-",
        "subrole": str(subrole) if ok_sub and subrole else "-",
        "chars": direct if direct is not None else measured,
        "source": "count" if direct is not None else
                  ("len(value)" if measured is not None else "-"),
        "has_range": bool(ok_r and rng is not None),
    }


def attribute_names(element):
    if element is None:
        return []
    err, names = AXUIElementCopyAttributeNames(element, None)
    return [str(n) for n in names] if err == 0 and names else []


def main() -> None:
    if not macos.accessibility_granted():
        macos.request_accessibility()
        sys.exit("  Accessibility not granted. Allow this terminal, then quit "
                 "and reopen it.")

    pump(0.2)
    launcher = NSWorkspace.sharedWorkspace().frontmostApplication()
    own = launcher.bundleIdentifier() if launcher else None
    print("\n  Click into a text field and type a few characters. ctrl+C to stop.")
    print(f"  (ignoring {own}, which hosts this probe)\n")
    seen_roles = set()
    last = None

    try:
        while True:
            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            bundle_id = app.bundleIdentifier() if app else None
            pid = app.processIdentifier() if app else None

            if bundle_id == own:
                pump(0.4)
                continue

            if pid is not None:
                macos.enable_manual_accessibility(pid)

            best = None
            for timeout in TIMEOUTS:
                for route, getter in (("system", focused_via_system),
                                      ("app", focused_via_app)):
                    el = (getter(timeout) if route == "system"
                          else getter(pid, timeout))
                    if el is None:
                        continue
                    info = describe(el)
                    if info["chars"] is not None:
                        best = (route, timeout, el, info)
                        break
                    if best is None:
                        best = (route, timeout, el, info)
                if best and best[3]["chars"] is not None:
                    break

            if best is None:
                row = (bundle_id, "focused: none")
                if row != last:
                    print(f"  {bundle_id:<34} focused element did not resolve")
                    last = row
                pump(0.4)
                continue

            route, timeout, element, info = best
            row = (bundle_id, info["role"], info["chars"], route, timeout,
                   info["source"])
            if row != last:
                verdict = "USABLE" if info["chars"] is not None else "no count"
                print(f"  {str(bundle_id):<34} {info['role']:<20}"
                      f" chars={str(info['chars']):>6} ({info['source']})"
                      f"  via {route}/{timeout}s  {verdict}")
                last = row

            key = (bundle_id, info["role"], info["subrole"])
            if key not in seen_roles:
                seen_roles.add(key)
                names = attribute_names(element)
                print(f"      role={info['role']} subrole={info['subrole']}"
                      f"  attributes ({len(names)}):")
                for i in range(0, len(names), 3):
                    print("        " + "  ".join(f"{n:<28}" for n in names[i:i + 3]))
                print()

            pump(0.4)
    except KeyboardInterrupt:
        print("\n  Stopped.\n")


if __name__ == "__main__":
    main()
