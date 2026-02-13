"""Player state detection: reads level, HP, and XP from the game UI."""

import logging
from typing import Optional

import cv2
import numpy as np

from src.vision.screen_capture import ScreenCapture
from src.vision.ocr_reader import OCRReader

logger = logging.getLogger(__name__)


# Default UI regions at 1920x1080 resolution.
# These represent where Blox Fruits renders each HUD element.
DEFAULT_REGIONS = {
    # Level display near top-center of screen
    "level": {"x": 860, "y": 20, "w": 200, "h": 40},
    # Health bar (left side, below character)
    "hp_bar": {"x": 30, "y": 960, "w": 280, "h": 24},
    # HP text overlay on the health bar
    "hp_text": {"x": 30, "y": 955, "w": 280, "h": 34},
    # XP bar at the very bottom of the screen
    "xp_bar": {"x": 0, "y": 1072, "w": 1920, "h": 8},
}

# Color range for health bar (green) in HSV
HP_BAR_HSV_LOW = np.array([35, 80, 80])
HP_BAR_HSV_HIGH = np.array([85, 255, 255])

# Color range for XP bar (blue/cyan) in HSV
XP_BAR_HSV_LOW = np.array([90, 80, 80])
XP_BAR_HSV_HIGH = np.array([130, 255, 255])


class PlayerState:
    """Reads and stores the player's current level, HP, and XP from the game UI.

    Uses OCR for text values (level, HP numbers) and pixel color analysis for
    bar fill percentages (HP bar, XP bar).
    """

    def __init__(
        self,
        screen_capture: Optional[ScreenCapture] = None,
        ocr_reader: Optional[OCRReader] = None,
        base_resolution: tuple[int, int] = (1920, 1080),
    ) -> None:
        """Initialize player state detector.

        Args:
            screen_capture: ScreenCapture instance. Creates one if None.
            ocr_reader: OCRReader instance. Creates one if None.
            base_resolution: The resolution UI regions were defined at.
        """
        self._screen = screen_capture or ScreenCapture()
        self._ocr = ocr_reader or OCRReader(self._screen)
        self._base_resolution = base_resolution

        # Cached state values
        self._level: int = 0
        self._hp: int = 0
        self._max_hp: int = 0
        self._xp_percent: float = 0.0

    # --- Public properties ---

    @property
    def level(self) -> int:
        """Current player level."""
        return self._level

    @property
    def hp(self) -> int:
        """Current HP."""
        return self._hp

    @property
    def max_hp(self) -> int:
        """Maximum HP."""
        return self._max_hp

    @property
    def xp_percent(self) -> float:
        """XP progress toward next level as a float 0.0 – 100.0."""
        return self._xp_percent

    # --- Update ---

    def update(self) -> None:
        """Refresh all player state values from a fresh screenshot."""
        screenshot = self._screen.capture_full()
        self._update_level(screenshot)
        self._update_hp(screenshot)
        self._update_xp(screenshot)
        logger.info(
            "PlayerState updated: level=%d hp=%d/%d xp=%.1f%%",
            self._level, self._hp, self._max_hp, self._xp_percent,
        )

    # --- Internal detection methods ---

    def _scale_region(self, region: dict[str, int]) -> dict[str, int]:
        """Scale a UI region from base resolution to actual screen resolution.

        Args:
            region: Dict with keys x, y, w, h at base resolution.

        Returns:
            Scaled region dict.
        """
        mon = self._screen.monitor
        sx = mon["width"] / self._base_resolution[0]
        sy = mon["height"] / self._base_resolution[1]
        return {
            "x": int(region["x"] * sx),
            "y": int(region["y"] * sy),
            "w": int(region["w"] * sx),
            "h": int(region["h"] * sy),
        }

    def _crop_region(self, screenshot: np.ndarray, region_name: str) -> np.ndarray:
        """Crop a named region from a full screenshot.

        Args:
            screenshot: Full screen BGR image.
            region_name: Key in DEFAULT_REGIONS.

        Returns:
            Cropped BGR image.
        """
        r = self._scale_region(DEFAULT_REGIONS[region_name])
        return screenshot[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]]

    def _update_level(self, screenshot: np.ndarray) -> None:
        """Detect current player level via OCR."""
        region = self._crop_region(screenshot, "level")
        level = self._ocr.read_number_from_image(region)
        if level is not None and 1 <= level <= 2550:
            self._level = level
        else:
            logger.debug("Could not read level from screen (got %s)", level)

    def _update_hp(self, screenshot: np.ndarray) -> None:
        """Detect current and max HP.

        Tries OCR first to read the HP text (e.g. "1234 / 5678").
        Falls back to pixel-based health bar fill analysis.
        """
        # Attempt OCR on HP text region
        hp_text_img = self._crop_region(screenshot, "hp_text")
        hp_parsed = self._parse_hp_text(self._ocr.read_text_from_image(hp_text_img))
        if hp_parsed is not None:
            self._hp, self._max_hp = hp_parsed
            return

        # Fallback: pixel color analysis on the health bar
        hp_bar_img = self._crop_region(screenshot, "hp_bar")
        fill = self._measure_bar_fill(hp_bar_img, HP_BAR_HSV_LOW, HP_BAR_HSV_HIGH)
        if self._max_hp > 0:
            self._hp = int(self._max_hp * fill)
        else:
            # Can't determine absolute HP without max; store percentage as HP
            self._hp = int(fill * 100)
            self._max_hp = 100
        logger.debug("HP from bar fill: %.1f%%", fill * 100)

    def _update_xp(self, screenshot: np.ndarray) -> None:
        """Detect XP progress from the XP bar fill percentage."""
        xp_bar_img = self._crop_region(screenshot, "xp_bar")
        fill = self._measure_bar_fill(xp_bar_img, XP_BAR_HSV_LOW, XP_BAR_HSV_HIGH)
        self._xp_percent = round(fill * 100, 1)

    # --- Utility methods ---

    @staticmethod
    def _parse_hp_text(text: str) -> Optional[tuple[int, int]]:
        """Parse HP text like '1234 / 5678' into (current_hp, max_hp).

        Args:
            text: Raw OCR text from the HP region.

        Returns:
            Tuple of (current_hp, max_hp) or None if parsing fails.
        """
        if not text:
            return None

        # Clean common OCR artifacts
        cleaned = text.replace("O", "0").replace("o", "0")
        cleaned = cleaned.replace("l", "1").replace("I", "1")
        cleaned = cleaned.replace(",", "").replace(" ", "")

        # Look for pattern like "1234/5678"
        import re
        match = re.search(r"(\d+)[/|](\d+)", cleaned)
        if match:
            current = int(match.group(1))
            maximum = int(match.group(2))
            if 0 < maximum and 0 <= current <= maximum:
                return current, maximum
        return None

    @staticmethod
    def _measure_bar_fill(
        bar_image: np.ndarray,
        hsv_low: np.ndarray,
        hsv_high: np.ndarray,
    ) -> float:
        """Measure how much of a horizontal bar is filled by a specific color.

        Scans columns from left to right and measures the filled portion.

        Args:
            bar_image: Cropped BGR image of the bar.
            hsv_low: Lower bound HSV color for the filled portion.
            hsv_high: Upper bound HSV color for the filled portion.

        Returns:
            Fill ratio between 0.0 and 1.0.
        """
        if bar_image.size == 0:
            return 0.0

        hsv = cv2.cvtColor(bar_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, hsv_low, hsv_high)

        # Calculate fill per column
        height, width = mask.shape[:2]
        if width == 0:
            return 0.0

        col_fill = np.sum(mask > 0, axis=0)
        threshold = height * 0.3  # Column is "filled" if 30%+ of its pixels match

        filled_cols = int(np.sum(col_fill >= threshold))
        return filled_cols / width
