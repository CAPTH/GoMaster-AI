"""Screen and target-window capture (mss / Pillow, plus Windows PrintWindow)."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np


class ScreenCapture:
    def __init__(self, monitor: int = 0):
        self.monitor_index = monitor
        self._sct = None
        self._win32 = self._init_win32()
        # WGC (Windows Graphics Capture) fallback state for apps that block PrintWindow
        self._wgc = None
        self._wgc_control = None
        self._wgc_hwnd = None
        try:
            import windows_capture  # noqa: F401

            self._wgc_available = True
        except Exception:
            self._wgc_available = False
        try:
            import mss

            self._sct = mss.mss()
            if monitor >= len(self._sct.monitors):
                self.monitor_index = 0
        except Exception:
            self._sct = None

    @staticmethod
    def _init_win32():
        try:
            import ctypes
            import win32con
            import win32gui
            import win32ui

            return {"ctypes": ctypes, "win32con": win32con, "win32gui": win32gui, "win32ui": win32ui}
        except Exception:
            return None

    @property
    def support_window_capture(self) -> bool:
        return self._win32 is not None

    @property
    def monitor_rect(self) -> tuple[int, int, int, int]:
        if self._sct is not None:
            m = self._sct.monitors[self.monitor_index]
            return int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"])
        from PIL import ImageGrab

        bbox = ImageGrab.grab().getbbox()
        return int(bbox[0]), int(bbox[1]), int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def grab(self, rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Return RGB uint8 array for the given screen (left, top, width, height)."""
        region = rect if rect is not None else self.monitor_rect
        left, top, width, height = (int(v) for v in region)
        width, height = max(1, width), max(1, height)
        if self._sct is not None:
            raw = np.asarray(
                self._sct.grab({"left": left, "top": top, "width": width, "height": height})
            )
            return np.ascontiguousarray(raw[:, :, 2::-1])
        from PIL import ImageGrab

        img = ImageGrab.grab(bbox=(left, top, left + width, top + height))
        return np.asarray(img.convert("RGB"))

    def window_title(self, hwnd: int) -> str:
        if not self._win32:
            return ""
        return self._win32["win32gui"].GetWindowText(hwnd)

    def window_client_rect(self, hwnd: int) -> tuple[int, int, int, int]:
        """Return absolute screen (left, top, width, height) of a window's client area."""
        w = self._win32
        if not w:
            return (0, 0, 0, 0)
        gui = w["win32gui"]
        l, t, r, b = gui.GetClientRect(hwnd)
        x, y = gui.ClientToScreen(hwnd, (0, 0))
        return int(x), int(y), int(r - l), int(b - t)

    def find_window_at(self, x: int, y: int, exclude_titles: tuple[str, ...] = ("GoMaster AI",)) -> Optional[int]:
        w = self._win32
        if not w:
            return None
        gui = w["win32gui"]
        hwnd = gui.WindowFromPoint((int(x), int(y)))
        root = gui.GetAncestor(hwnd, w["win32con"].GA_ROOT)
        if root:
            hwnd = root
        while hwnd and not gui.IsWindowVisible(hwnd):
            hwnd = gui.GetParent(hwnd)
        if not hwnd or hwnd == gui.GetDesktopWindow():
            return None
        title = gui.GetWindowText(hwnd)
        if any(tag in title for tag in exclude_titles):
            return None
        return int(hwnd)

    def find_window_by_title(self, title_substring: str, exclude_titles: tuple[str, ...] = ("GoMaster AI",)) -> Optional[int]:
        """Re-locate a window by title substring (handles client restarts)."""
        w = self._win32
        if not w or not title_substring:
            return None
        gui = w["win32gui"]
        found: list[int] = []

        def cb(hwnd, _):
            if gui.IsWindowVisible(hwnd):
                text = gui.GetWindowText(hwnd)
                if title_substring[:12] and title_substring[:12] in text and not any(
                    t in text for t in exclude_titles
                ):
                    found.append(hwnd)

        try:
            gui.EnumWindows(cb, None)
        except Exception:
            return None
        return int(found[0]) if found else None

    def is_window_valid(self, hwnd: int) -> bool:
        return bool(self._win32 and self._win32["win32gui"].IsWindow(hwnd) and self._win32["win32gui"].IsWindowVisible(hwnd))

    def grab_window(self, hwnd: int) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Capture a window's client area via PrintWindow (works when occluded).

        Returns (RGB image, absolute client origin) or None on failure.
        """
        w = self._win32
        if not w or not w["win32gui"].IsWindow(hwnd):
            return None
        gui, ui, ctypes = w["win32gui"], w["win32ui"], w["ctypes"]
        l, t, r, b = gui.GetClientRect(hwnd)
        width, height = int(r - l), int(b - t)
        if width < 80 or height < 80:
            return None
        origin = gui.ClientToScreen(hwnd, (0, 0))
        hwnd_dc = gui.GetWindowDC(hwnd)
        mfc_dc = ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        bitmap = ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(bitmap)
            ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 3)  # CLIENTONLY | RENDERFULLCONTENT
            if not ok:
                return None
            bits = bitmap.GetBitmapBits(True)
            img = np.frombuffer(bits, dtype=np.uint8).reshape(height, width, 4)[:, :, 2::-1].copy()
            if float(np.std(img)) < 1.5:  # blank / unsupported GPU surface
                return None
            return np.ascontiguousarray(img), (int(origin[0]), int(origin[1]))
        except Exception:
            return None
        finally:
            try:
                gui.ReleaseDC(hwnd, hwnd_dc)
            except Exception:
                pass
            try:
                save_dc.DeleteDC()
                mfc_dc.DeleteDC()
                ui.DeleteObject(bitmap.GetHandle())
            except Exception:
                pass

    def grab_window_any(self, hwnd: int) -> tuple[np.ndarray, tuple[int, int]] | None:
        """PrintWindow first; when the app blocks it (e.g. Unity D3D games),
        fall back to Windows Graphics Capture, which also works while occluded."""
        got = self.grab_window(hwnd)
        if got is not None:
            self._wgc_failed_for = None
            return got
        # PrintWindow blocked: use a persistent WGC session for this hwnd
        if not self._wgc_available:
            return None
        try:
            if self._wgc is not None and self._wgc_hwnd != hwnd:
                self._stop_wgc()  # avoid leaking a WGC session for the old window
            if self._wgc is None or self._wgc_hwnd != hwnd:
                self._start_wgc(hwnd)
            state = self._wgc
            state["event"].clear()
            if state["closed"]:
                raise RuntimeError("WGC session closed")
            if not state["event"].wait(timeout=0.8):
                return None
            frame = state["frame"]
            if frame is None:
                return None
            origin = self._win32["win32gui"].ClientToScreen(hwnd, (0, 0))
            return frame, (int(origin[0]), int(origin[1]))
        except Exception:
            self._stop_wgc()
            return None

    def _start_wgc(self, hwnd: int):
        from windows_capture import WindowsCapture

        wc = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False)
        state = {"frame": None, "event": threading.Event(), "closed": False}

        @wc.event
        def on_frame_arrived(frame, control):
            try:
                arr = frame.frame_buffer
                # BGRA -> RGB copy, kept small so the analysis thread always sees a fresh frame
                state["frame"] = np.ascontiguousarray(arr[:, :, 2::-1])
                state["event"].set()
            except Exception:
                pass

        @wc.event
        def on_closed(control):
            state["closed"] = True

        self._wgc_control = wc.start_free_threaded()
        self._wgc = state
        self._wgc_hwnd = hwnd

    def _stop_wgc(self):
        try:
            if self._wgc_control is not None:
                self._wgc_control.stop()
        except Exception:
            pass
        self._wgc = None
        self._wgc_control = None
        self._wgc_hwnd = None

    def close(self):
        self._stop_wgc()
        if self._sct is not None:
            self._sct.close()
            self._sct = None
