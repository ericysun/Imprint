"""Everything that touches macOS: the keyboard event tap, Accessibility reads of the focused field, clipboard length, and keystroke injection. Also holds the table of which apps Imprint watches and how each one submits a message."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, FrozenSet, Optional

from AppKit import NSPasteboard, NSPasteboardTypeString, NSWorkspace
from ApplicationServices import (
    AXIsProcessTrusted,
    AXIsProcessTrustedWithOptions,
    AXUIElementCopyAttributeValue,
    AXUIElementCreateApplication,
    AXUIElementCreateSystemWide,
    AXUIElementSetAttributeValue,
    AXUIElementSetMessagingTimeout,
    kAXFocusedUIElementAttribute,
    kAXNumberOfCharactersAttribute,
    kAXTrustedCheckOptionPrompt,
    kAXValueAttribute,
)
from Quartz import (
    CFMachPortCreateRunLoopSource,
    CFRunLoopAddSource,
    CFRunLoopGetCurrent,
    CFRunLoopRunInMode,
    CGEventCreateKeyboardEvent,
    CGEventGetFlags,
    CGEventGetIntegerValueField,
    CGEventKeyboardSetUnicodeString,
    CGEventMaskBit,
    CGEventPost,
    CGEventSetFlags,
    CGEventSetIntegerValueField,
    CGEventTapCreate,
    CGEventTapEnable,
    kCFRunLoopCommonModes,
    kCFRunLoopDefaultMode,
    kCGEventFlagMaskAlternate,
    kCGEventFlagMaskCommand,
    kCGEventFlagMaskControl,
    kCGEventFlagMaskShift,
    kCGEventKeyDown,
    kCGEventSourceUserData,
    kCGEventTapDisabledByTimeout,
    kCGEventTapDisabledByUserInput,
    kCGEventTapOptionDefault,
    kCGHeadInsertEventTap,
    kCGHIDEventTap,
    kCGKeyboardEventAutorepeat,
    kCGKeyboardEventKeycode,
    kCGSessionEventTap,
)

from logic import KeyClass

MARKER = 0x494D5052

AX_TIMEOUT_SECONDS = 0.1


KEY_RETURN = 36
KEY_KP_ENTER = 76
KEY_V = 9
KEY_TAB = 48
KEY_SPACE = 49
KEY_BACKSPACE = 51
KEY_ESCAPE = 53
KEY_FORWARD_DELETE = 117
KEY_DOWN_ARROW = 125

RETURN_KEYS = frozenset({KEY_RETURN, KEY_KP_ENTER})
DELETE_KEYS = frozenset({KEY_BACKSPACE, KEY_FORWARD_DELETE})
NAV_KEYS = frozenset({123, 124, 125, 126, 115, 119, 116, 121})
MODIFIER_KEYS = frozenset({54, 55, 56, 57, 58, 59, 60, 61, 62, 63})
NONCHAR_KEYS = frozenset(
    {KEY_ESCAPE, 122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113}
)

MOD_MASK = (
    kCGEventFlagMaskShift
    | kCGEventFlagMaskCommand
    | kCGEventFlagMaskControl
    | kCGEventFlagMaskAlternate
)
SHORTCUT_MASK = (
    kCGEventFlagMaskCommand | kCGEventFlagMaskControl | kCGEventFlagMaskAlternate
)


def is_bare(flags: int) -> bool:
    return (flags & MOD_MASK) == 0


def classify(keycode: int, flags: int) -> KeyClass:
    if keycode in RETURN_KEYS:
        return KeyClass.RETURN
    if keycode in DELETE_KEYS:
        return KeyClass.DELETE
    if keycode in NAV_KEYS:
        return KeyClass.NAVIGATION
    if keycode in MODIFIER_KEYS:
        return KeyClass.MODIFIER
    if keycode in NONCHAR_KEYS:
        return KeyClass.OTHER
    if flags & SHORTCUT_MASK:
        return KeyClass.OTHER
    return KeyClass.CHARACTER


@dataclass(frozen=True)
class AppConfig:
    name: str
    trigger_keys: FrozenSet[int]
    prepend_newline: bool
    repost_trigger: bool
    move_to_end: bool
    prefer_reconstruction: bool = False


APPS = {
    "com.apple.MobileSMS": AppConfig(
        "Messages", RETURN_KEYS, prepend_newline=True,
        repost_trigger=True, move_to_end=False,
    ),
    "com.apple.mail": AppConfig(
        "Mail", RETURN_KEYS, prepend_newline=True,
        repost_trigger=False, move_to_end=True,
    ),
    "com.google.Chrome": AppConfig(
        "Chrome", RETURN_KEYS, prepend_newline=True,
        repost_trigger=False, move_to_end=False,
        prefer_reconstruction=True,
    ),
}


def is_paste(keycode: int, flags: int) -> bool:
    return keycode == KEY_V and bool(flags & kCGEventFlagMaskCommand)


def clipboard_length() -> int:
    text = NSPasteboard.generalPasteboard().stringForType_(NSPasteboardTypeString)
    return len(text) if text else 0


def frontmost_app():
    return NSWorkspace.sharedWorkspace().frontmostApplication()


def frontmost_bundle_id() -> Optional[str]:
    app = frontmost_app()
    return app.bundleIdentifier() if app else None


_system_element = AXUIElementCreateSystemWide()
AXUIElementSetMessagingTimeout(_system_element, AX_TIMEOUT_SECONDS)


def accessibility_granted() -> bool:
    return bool(AXIsProcessTrusted())


def request_accessibility() -> bool:
    return bool(
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
    )


_app_elements: dict = {}


def _app_element(pid: int):
    element = _app_elements.get(pid)
    if element is None:
        element = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(element, AX_TIMEOUT_SECONDS)
        _app_elements[pid] = element
    return element


_manual_accessibility_done = set()


def enable_manual_accessibility(pid: int) -> None:
    if pid in _manual_accessibility_done:
        return
    _manual_accessibility_done.add(pid)
    AXUIElementSetAttributeValue(_app_element(pid), "AXManualAccessibility", True)


def focused_element():
    app = frontmost_app()
    if app is not None:
        err, element = AXUIElementCopyAttributeValue(
            _app_element(app.processIdentifier()),
            kAXFocusedUIElementAttribute,
            None,
        )
        if err == 0 and element is not None:
            return element
    err, element = AXUIElementCopyAttributeValue(
        _system_element, kAXFocusedUIElementAttribute, None
    )
    return element if err == 0 else None


def char_count() -> Optional[int]:
    element = focused_element()
    if element is None:
        return None

    err, value = AXUIElementCopyAttributeValue(
        element, kAXNumberOfCharactersAttribute, None
    )
    if err == 0 and value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass

    err, value = AXUIElementCopyAttributeValue(element, kAXValueAttribute, None)
    if err == 0 and value is not None:
        try:
            return len(str(value))
        except (TypeError, ValueError):
            return None
    return None


def wait_for_growth(
    before: int, timeout: float = 0.5, poll: float = 0.01
) -> Optional[int]:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        current = char_count()
        if current is not None and current > before:
            return current
        time.sleep(poll)
    return None


def _marked_event(keycode: int, down: bool):
    event = CGEventCreateKeyboardEvent(None, keycode, down)
    CGEventSetIntegerValueField(event, kCGEventSourceUserData, MARKER)
    return event


def type_text(text: str) -> None:
    utf16_length = len(text.encode("utf-16-le")) // 2
    for down in (True, False):
        event = _marked_event(0, down)
        CGEventKeyboardSetUnicodeString(event, utf16_length, text)
        CGEventPost(kCGHIDEventTap, event)


def post_key(keycode: int, flags: int = 0) -> None:
    for down in (True, False):
        event = _marked_event(keycode, down)
        CGEventSetFlags(event, flags)
        CGEventPost(kCGHIDEventTap, event)


class TapError(RuntimeError):
    pass


class Tap:

    def __init__(self, handler: Callable[[int, int], bool]) -> None:
        self._handler = handler
        self._tap = None

    def _callback(self, proxy, event_type, event, refcon):
        if event_type in (kCGEventTapDisabledByTimeout,
                          kCGEventTapDisabledByUserInput):
            if self._tap is not None:
                CGEventTapEnable(self._tap, True)
            return event

        if CGEventGetIntegerValueField(event, kCGEventSourceUserData) == MARKER:
            return event

        if CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat):
            return event

        keycode = int(CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode))
        flags = int(CGEventGetFlags(event))
        try:
            swallow = self._handler(keycode, flags)
        except Exception:
            import traceback

            traceback.print_exc()
            return event
        return None if swallow else event

    def start(self) -> None:
        self._tap = CGEventTapCreate(
            kCGSessionEventTap,
            kCGHeadInsertEventTap,
            kCGEventTapOptionDefault,
            CGEventMaskBit(kCGEventKeyDown),
            self._callback,
            None,
        )
        if self._tap is None:
            raise TapError(
                "Could not create the event tap. Grant Accessibility "
                "permission to the app running this (System Settings -> "
                "Privacy & Security -> Accessibility), then restart it."
            )
        source = CFMachPortCreateRunLoopSource(None, self._tap, 0)
        CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes)
        CGEventTapEnable(self._tap, True)

    def stop(self) -> None:
        if self._tap is not None:
            CGEventTapEnable(self._tap, False)

    @staticmethod
    def run_forever() -> None:
        while True:
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, False)
