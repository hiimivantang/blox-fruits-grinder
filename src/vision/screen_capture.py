"""Screen capture module using mss for fast screenshot capture."""

import numpy as np
import mss
import mss.tools


class ScreenCapture:
    """Captures screenshots of the screen for the bot to read game state.

    Uses mss for fast screen capture (5+ FPS). Returns images as numpy arrays
    in BGR format for OpenCV compatibility.
    """

    def __init__(self, monitor_index: int = 1) -> None:
        """Initialize screen capture.

        Args:
            monitor_index: Which monitor to capture (1 = primary, 2+ = secondary).
        """
        self._sct = mss.mss()
        self._monitor_index = monitor_index

    @property
    def monitor(self) -> dict[str, int]:
        """Return the monitor geometry dict for the selected monitor."""
        return self._sct.monitors[self._monitor_index]  # type: ignore[return-value]

    def capture_full(self) -> np.ndarray:
        """Capture the full screen (primary monitor).

        Returns:
            numpy array in BGR format (height, width, 3).
        """
        screenshot = self._sct.grab(self.monitor)
        # mss returns BGRA; convert to BGR by dropping alpha channel
        img = np.array(screenshot, dtype=np.uint8)
        return img[:, :, :3]

    def capture_region(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Capture a specific rectangular region of the screen.

        Args:
            x: Left edge of the region.
            y: Top edge of the region.
            w: Width of the region.
            h: Height of the region.

        Returns:
            numpy array in BGR format (h, w, 3).
        """
        region = {"left": x, "top": y, "width": w, "height": h}
        screenshot = self._sct.grab(region)
        img = np.array(screenshot, dtype=np.uint8)
        return img[:, :, :3]

    def close(self) -> None:
        """Release mss resources."""
        self._sct.close()
