"""Open a browser and interact with its visible window on macOS."""

import ctypes
import subprocess
import sys
import time

BROWSERS = {"chrome": "Google Chrome", "safari": "Safari"}
POINTER_DELAY = 5


def open_search_page(url: str, app: str) -> None:
    if sys.platform != "darwin":
        raise ValueError("GUI page saving requires macOS")
    accessibility = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    is_process_trusted = accessibility.AXIsProcessTrusted
    is_process_trusted.argtypes = []
    is_process_trusted.restype = ctypes.c_ubyte
    if not is_process_trusted():
        raise ValueError("Enable Accessibility for the app running this command in macOS System Settings")

    import AppKit
    import pyautogui
    import Quartz

    print(
        f"Place the cursor over a blank area of the {app} page within {POINTER_DELAY} seconds.",
        file=sys.stderr,
        flush=True,
    )
    subprocess.run(["open", "-a", app, url], check=True)
    time.sleep(POINTER_DELAY)

    # PyObjC exposes NSWorkspace dynamically.
    workspace = getattr(AppKit, "NSWorkspace").sharedWorkspace()
    active_app = workspace.frontmostApplication()
    if active_app is None or active_app.localizedName() != app:
        raise ValueError(f"{app} is not the active application")
    x, y = pyautogui.position()
    # PyObjC also exposes these Quartz constants dynamically.
    window_options = (
        getattr(Quartz, "kCGWindowListOptionOnScreenOnly")
        | getattr(Quartz, "kCGWindowListExcludeDesktopElements")
    )
    list_windows = getattr(Quartz, "CGWindowListCopyWindowInfo")
    windows = list_windows(window_options, getattr(Quartz, "kCGNullWindowID"))
    for window in windows or ():
        bounds = window["kCGWindowBounds"]
        if (
            window["kCGWindowLayer"] == 0
            and bounds["X"] <= x < bounds["X"] + bounds["Width"]
            and bounds["Y"] <= y < bounds["Y"] + bounds["Height"]
        ):
            if window["kCGWindowOwnerPID"] == active_app.processIdentifier():
                break
            raise ValueError("Cursor is over another application's window")
    else:
        raise ValueError(f"Cursor is outside the {app} window")
    pyautogui.rightClick(x, y)


    # Use the browser's native Save As shortcut after closing the context menu.
    pyautogui.press("escape")
    pyautogui.hotkey("command", "s")
