"""Windows desktop automation tools built on pywinauto (UIA backend).

Zero framework dependencies — exposes plain Python methods via ``.tools()``
for use with ``yapwrap.demo.DemoAgent`` (or any agent framework).

The model never deals with pixel coordinates: it lists windows, reads a window
as a numbered list of controls, and acts on a control by its number.
"""

from __future__ import annotations

import ctypes
import subprocess
import time
from collections.abc import Callable
from typing import Any, Dict, List, Optional

INTERACTIVE = {
    "Button", "Edit", "ComboBox", "CheckBox", "RadioButton", "Hyperlink",
    "MenuItem", "TabItem", "ListItem", "TreeItem", "DataItem", "Document",
    "SplitButton", "Slider", "Spinner",
}
MAX_ELEMENTS = 120

KEY_MAP = {
    "ctrl": "^", "control": "^", "alt": "%", "shift": "+",
    "win": "{VK_LWIN}", "enter": "{ENTER}", "return": "{ENTER}", "tab": "{TAB}",
    "esc": "{ESC}", "escape": "{ESC}", "space": " ", "backspace": "{BACKSPACE}",
    "delete": "{DELETE}", "up": "{UP}", "down": "{DOWN}", "left": "{LEFT}",
    "right": "{RIGHT}", "home": "{HOME}", "end": "{END}",
    "pageup": "{PGUP}", "pagedown": "{PGDN}",
}
MODIFIERS = {"ctrl", "control", "alt", "shift"}


def _escape(text: str) -> str:
    out = []
    for ch in text:
        if ch in "{}()+^%~[]":
            out.append("{" + ch + "}")
        elif ch == "\n":
            out.append("{ENTER}")
        elif ch == "\t":
            out.append("{TAB}")
        else:
            out.append(ch)
    return "".join(out)


class WindowsTools:
    """See and control Windows apps by window title and control number."""

    def __init__(self, desktop: Any = None) -> None:
        self._desktop = desktop
        self._send_keys: Any = None
        self.elements: Dict[int, Any] = {}
        self.window: Any = None

    def _ensure_backend(self) -> tuple[Any, Any]:
        if self._desktop is None or self._send_keys is None:
            try:
                from pywinauto import Desktop
                from pywinauto.keyboard import send_keys
            except ImportError as exc:
                raise ImportError(
                    "WindowsTools requires pywinauto on Windows (`uv pip install pywinauto`)."
                ) from exc
            if self._desktop is None:
                self._desktop = Desktop(backend="uia")
            if self._send_keys is None:
                self._send_keys = send_keys
        return self._desktop, self._send_keys

    def tools(self) -> list[Callable[..., Any]]:
        """Return the tool callables to pass to DemoAgent(tools=...)."""
        return [
            self.list_windows,
            self.open_app,
            self.focus_window,
            self.read_window,
            self.click_element,
            self.type_text,
            self.press_keys,
            self.close_or_minimize_window,
            self.wait,
        ]

    def _find_window(self, title: str):
        desktop, _ = self._ensure_backend()
        needle = title.lower()
        matches = [
            w for w in desktop.windows()
            if w.is_visible() and needle in (w.window_text() or "").lower()
        ]
        return matches[0] if matches else None

    def list_windows(self) -> str:
        """List the visible top-level windows. Use this to see what is open."""
        desktop, _ = self._ensure_backend()
        titles = [w.window_text() for w in desktop.windows() if w.is_visible()]
        titles = [t for t in titles if t.strip()]
        return "\n".join(titles) or "No visible windows."

    def open_app(self, target: str) -> str:
        """Open an app, file, folder, or URL like the Windows Run box (e.g. 'notepad', 'chrome', 'calc', 'https://example.com')."""
        self._ensure_backend()
        subprocess.Popen(["cmd", "/c", "start", "", target], creationflags=0x08000000)
        time.sleep(2)
        return (
            f"Started {target!r}.\nOpen windows:\n{self.list_windows()}"
            + self._observe(1.0)
            + "\nCheck this result: is it the screen you expected (not a profile picker, sign-in or dialog)?"
        )

    def focus_window(self, title: str) -> str:
        """Bring a window matching title (case-insensitive) to the front so later actions go to it."""
        window = self._find_window(title)
        if window is None:
            return f"No visible window matches {title!r}. Call list_windows."
        if window.is_minimized():
            window.restore()
        window.set_focus()
        self.window = window
        return f"Focused {window.window_text()!r}." + self._observe(0.5)

    def read_window(self, title: Optional[str] = None) -> str:
        """List clickable and typeable controls in a window, each with a number. Call after focusing and after changes."""
        window = self._find_window(title) if title else self.window
        if window is None:
            return "No window selected. Call focus_window first."
        return self._describe(window)

    def _observe(self, delay: float = 1.0) -> str:
        """Describe whatever window is in front now, so every action reports its own result."""
        desktop, _ = self._ensure_backend()
        time.sleep(delay)
        try:
            handle = ctypes.windll.user32.GetForegroundWindow()
            window = desktop.window(handle=handle).wrapper_object()
            return "\n\nRESULT - the window now in front:\n" + self._describe(window)
        except Exception as exc:
            return f"\n\nRESULT - could not read the front window ({exc}). Call list_windows."

    def _describe(self, window: Any) -> str:
        self.window = window
        self.elements = {}
        lines = []
        for control in window.descendants():
            try:
                kind = control.element_info.control_type
                if kind not in INTERACTIVE or not control.is_visible():
                    continue
                name = (control.window_text() or "").strip().replace("\n", " ")[:80]
                if not name and kind not in ("Edit", "Document", "ComboBox"):
                    continue
            except Exception:
                continue
            index = len(self.elements) + 1
            self.elements[index] = control
            lines.append(f"{index} [{kind}] {name}")
            if index >= MAX_ELEMENTS:
                lines.append("... more controls hidden; narrow the task or scroll.")
                break
        return f"Window: {window.window_text()}\n" + ("\n".join(lines) or "No controls found.")

    def _get(self, number: int):
        control = self.elements.get(number)
        if control is None:
            raise KeyError(f"No control {number}. Call read_window first.")
        return control

    def click_element(self, number: int, double: bool = False, right: bool = False) -> str:
        """Click a control by its number from read_window."""
        try:
            control = self._get(number)
            name = control.window_text()
            if double:
                control.double_click_input()
            elif right:
                control.right_click_input()
            else:
                try:
                    control.invoke()
                except Exception:
                    control.click_input()
            return f"Clicked {number} ({name!r})." + self._observe()
        except Exception as exc:
            return f"Could not click {number}: {exc}"

    def type_text(self, text: str, number: Optional[int] = None, replace: bool = False) -> str:
        """Type text into a control number (or the currently focused field). Set replace=True to select all first."""
        _, send_keys = self._ensure_backend()
        try:
            if number is not None:
                control = self._get(number)
                control.set_focus()
            if replace:
                send_keys("^a")
            send_keys(_escape(text), with_spaces=True, pause=0.02)
            return f"Typed {text!r}." + self._observe(0.5)
        except Exception as exc:
            return f"Could not type: {exc}"

    def press_keys(self, keys: List[str]) -> str:
        """Press one key or a combination (e.g. ['enter'], ['ctrl', 'l'], ['alt', 'f4'], ['win'])."""
        _, send_keys = self._ensure_backend()
        prefix = "".join(KEY_MAP[k.lower()] for k in keys if k.lower() in MODIFIERS)
        rest = [k for k in keys if k.lower() not in MODIFIERS]
        parts = []
        for key in rest:
            low = key.lower()
            if low in KEY_MAP:
                parts.append(KEY_MAP[low])
            elif len(low) == 1:
                parts.append(_escape(low))
            else:
                parts.append("{" + key.upper() + "}")
        try:
            send_keys(prefix + "".join(parts) if prefix else "".join(parts), pause=0.05)
            return f"Pressed {'+'.join(keys)}." + self._observe()
        except Exception as exc:
            return f"Could not press {keys}: {exc}"

    def close_or_minimize_window(self, title: str, action: str = "minimize") -> str:
        """Minimize or close a window matching title. Ask the user before closing windows with unsaved work."""
        window = self._find_window(title)
        if window is None:
            return f"No visible window matches {title!r}."
        name = window.window_text()
        if action == "close":
            window.close()
        else:
            window.minimize()
        return f"{action.capitalize()}d {name!r}."

    def wait(self, seconds: float = 1.0) -> str:
        """Wait for an app or page to finish loading (up to 10 seconds)."""
        seconds = min(max(seconds, 0.0), 10.0)
        time.sleep(seconds)
        return f"Waited {seconds} seconds."
