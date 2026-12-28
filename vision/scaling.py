"""Logical (Qt) <-> physical (screen pixel) coordinate scaling for HiDPI displays."""

from __future__ import annotations


class DisplayScaling:
    def __init__(self):
        self._dpr: float | None = None

    def device_pixel_ratio(self) -> float:
        if self._dpr is None:
            try:
                from PyQt5.QtWidgets import QApplication

                scr = QApplication.primaryScreen()
                self._dpr = float(scr.devicePixelRatio()) if scr is not None else 1.0
            except Exception:
                self._dpr = 1.0
        return self._dpr

    def reset(self):
        self._dpr = None

    def logical_to_physical(self, x: float, y: float) -> tuple[float, float]:
        dpr = self.device_pixel_ratio()
        return x * dpr, y * dpr

    def physical_to_logical(self, x: float, y: float) -> tuple[float, float]:
        dpr = self.device_pixel_ratio()
        return x / dpr, y / dpr
