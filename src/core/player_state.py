"""Player state detection: reads level, HP, XP, sea, location, stats, and fruit from the game UI."""

import logging
import re
import time
from typing import Optional

import cv2
import numpy as np

from src.vision.screen_capture import ScreenCapture
from src.vision.ocr_reader import OCRReader
from src.automation.input_controller import InputController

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
    # Location/island name text (top-left area of screen)
    "location": {"x": 20, "y": 60, "w": 350, "h": 35},
    # Sea indicator text near the location area
    "sea_indicator": {"x": 20, "y": 95, "w": 250, "h": 30},
    # Stats menu panel regions (when stats menu is open).
    # The stats menu is opened with the character info key and shows
    # stat names + values in a vertical list on the left side.
    "stats_panel": {"x": 50, "y": 200, "w": 350, "h": 400},
    # Unspent stat points display at top of stats panel
    "stat_points_header": {"x": 50, "y": 170, "w": 350, "h": 35},
    # Individual stat value rows (relative to stats_panel top)
    "stat_melee": {"x": 200, "y": 245, "w": 150, "h": 30},
    "stat_defense": {"x": 200, "y": 285, "w": 150, "h": 30},
    "stat_sword": {"x": 200, "y": 325, "w": 150, "h": 30},
    "stat_gun": {"x": 200, "y": 365, "w": 150, "h": 30},
    "stat_blox_fruit": {"x": 200, "y": 405, "w": 150, "h": 30},
    # Equipped fruit indicator (inventory or HUD slot)
    "equipped_fruit": {"x": 1650, "y": 950, "w": 250, "h": 35},
}

# Stat names in display order matching menu layout
STAT_NAMES = ["melee", "defense", "sword", "gun", "blox_fruit"]

# Color range for health bar (green) in HSV
HP_BAR_HSV_LOW = np.array([35, 80, 80])
HP_BAR_HSV_HIGH = np.array([85, 255, 255])

# Color range for XP bar (blue/cyan) in HSV
XP_BAR_HSV_LOW = np.array([90, 80, 80])
XP_BAR_HSV_HIGH = np.array([130, 255, 255])


class PlayerState:
    """Reads and stores the player's level, HP, XP, sea, location, stats, and fruit.

    Uses OCR for text values (level, HP numbers, location, stats) and pixel
    color analysis for bar fill percentages (HP bar, XP bar).
    """

    def __init__(
        self,
        screen_capture: Optional[ScreenCapture] = None,
        ocr_reader: Optional[OCRReader] = None,
        input_controller: Optional[InputController] = None,
        base_resolution: tuple[int, int] = (1920, 1080),
    ) -> None:
        """Initialize player state detector.

        Args:
            screen_capture: ScreenCapture instance. Creates one if None.
            ocr_reader: OCRReader instance. Creates one if None.
            input_controller: InputController instance for opening menus. Creates one if None.
            base_resolution: The resolution UI regions were defined at.
        """
        self._screen = screen_capture or ScreenCapture()
        self._ocr = ocr_reader or OCRReader(self._screen)
        self._input = input_controller or InputController()
        self._base_resolution = base_resolution

        # Cached state values
        self._level: int = 0
        self._hp: int = 0
        self._max_hp: int = 0
        self._xp_percent: float = 0.0
        self._sea: str = "First"
        self._island: str = ""
        self._stats: dict[str, int] = {
            "melee": 0, "defense": 0, "sword": 0, "gun": 0, "blox_fruit": 0,
        }
        self._unspent_points: int = 0
        self._equipped_fruit: str = ""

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

    @property
    def sea(self) -> str:
        """Current sea: 'First', 'Second', or 'Third'."""
        return self._sea

    @property
    def island(self) -> str:
        """Current island/zone name."""
        return self._island

    @property
    def stats(self) -> dict[str, int]:
        """Stat point distribution: melee, defense, sword, gun, blox_fruit."""
        return dict(self._stats)

    @property
    def unspent_points(self) -> int:
        """Number of unspent stat points available."""
        return self._unspent_points

    @property
    def equipped_fruit(self) -> str:
        """Currently equipped Devil Fruit name (empty string if none)."""
        return self._equipped_fruit

    # --- Update ---

    def update(self) -> None:
        """Refresh all player state values from a fresh screenshot.

        Reads HUD values (level, HP, XP, sea, island, fruit) from the screen.
        Does NOT open the stats menu — call update_stats() separately when
        you need fresh stat data, as it requires UI interaction.
        """
        screenshot = self._screen.capture_full()
        self._update_level(screenshot)
        self._update_hp(screenshot)
        self._update_xp(screenshot)
        self._update_sea(screenshot)
        self._update_island(screenshot)
        self._update_equipped_fruit(screenshot)
        logger.info(
            "PlayerState updated: level=%d hp=%d/%d xp=%.1f%% sea=%s island=%s fruit=%s",
            self._level, self._hp, self._max_hp, self._xp_percent,
            self._sea, self._island, self._equipped_fruit,
        )

    def update_stats(self) -> None:
        """Read stat points by opening the stats menu, reading values, then closing it.

        This method sends keyboard input to open/close the stats menu, so it
        should only be called when the game is in a safe state (not mid-combat).
        """
        # Open stats menu (M key in Blox Fruits)
        self._input.key_press("m")
        time.sleep(0.8)  # Wait for menu animation

        screenshot = self._screen.capture_full()
        self._update_stat_values(screenshot)
        self._update_unspent_points(screenshot)

        # Close stats menu
        self._input.key_press("m")
        time.sleep(0.3)

        logger.info(
            "Stats updated: melee=%d defense=%d sword=%d gun=%d fruit=%d unspent=%d",
            self._stats["melee"], self._stats["defense"],
            self._stats["sword"], self._stats["gun"],
            self._stats["blox_fruit"], self._unspent_points,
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

    def _update_sea(self, screenshot: np.ndarray) -> None:
        """Detect current sea from the sea indicator text or infer from level.

        Tries OCR on the sea indicator region first. If that fails, infers
        the sea from the player's current level.
        """
        region = self._crop_region(screenshot, "sea_indicator")
        text = self._ocr.read_text_from_image(region).lower()

        detected = self._parse_sea_text(text)
        if detected:
            self._sea = detected
        elif self._level > 0:
            # Infer from level as fallback
            self._sea = self._sea_from_level(self._level)
        logger.debug("Sea detection: text=%r -> %s", text, self._sea)

    def _update_island(self, screenshot: np.ndarray) -> None:
        """Detect current island/zone name from the location text on screen."""
        region = self._crop_region(screenshot, "location")
        text = self._ocr.read_text_from_image(region).strip()
        if text:
            self._island = text
        logger.debug("Island detection: %r", self._island)

    def _update_equipped_fruit(self, screenshot: np.ndarray) -> None:
        """Detect currently equipped Devil Fruit name from UI indicator."""
        region = self._crop_region(screenshot, "equipped_fruit")
        text = self._ocr.read_text_from_image(region).strip()
        if text:
            self._equipped_fruit = text
        logger.debug("Equipped fruit: %r", self._equipped_fruit)

    def _update_stat_values(self, screenshot: np.ndarray) -> None:
        """Read individual stat values from the open stats menu."""
        for stat_name in STAT_NAMES:
            region_key = f"stat_{stat_name}"
            if region_key not in DEFAULT_REGIONS:
                continue
            region = self._crop_region(screenshot, region_key)
            value = self._ocr.read_number_from_image(region)
            if value is not None and value >= 0:
                self._stats[stat_name] = value
            else:
                logger.debug("Could not read stat %s (got %s)", stat_name, value)

    def _update_unspent_points(self, screenshot: np.ndarray) -> None:
        """Read number of unspent stat points from the stats panel header."""
        region = self._crop_region(screenshot, "stat_points_header")
        text = self._ocr.read_text_from_image(region)
        points = self._parse_unspent_points(text)
        if points is not None:
            self._unspent_points = points
        logger.debug("Unspent points: %d (raw: %r)", self._unspent_points, text)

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

    @staticmethod
    def _parse_sea_text(text: str) -> Optional[str]:
        """Parse sea name from OCR text.

        Looks for keywords like 'first', 'second', 'third', '1st', '2nd', '3rd'
        in the text.

        Args:
            text: Lowercase OCR text from the sea indicator region.

        Returns:
            'First', 'Second', or 'Third', or None if unrecognized.
        """
        if not text:
            return None
        if "first" in text or "1st" in text or "sea 1" in text:
            return "First"
        if "second" in text or "2nd" in text or "sea 2" in text:
            return "Second"
        if "third" in text or "3rd" in text or "sea 3" in text:
            return "Third"
        return None

    @staticmethod
    def _sea_from_level(level: int) -> str:
        """Infer the current sea from the player's level.

        Args:
            level: Player level (1-2550).

        Returns:
            'First', 'Second', or 'Third'.
        """
        if level < 700:
            return "First"
        elif level < 1500:
            return "Second"
        else:
            return "Third"

    @staticmethod
    def _parse_unspent_points(text: str) -> Optional[int]:
        """Parse unspent stat points from the stats panel header text.

        The header typically shows something like 'Stat Points: 5' or
        'Points Available: 12'.

        Args:
            text: Raw OCR text from the stat points header region.

        Returns:
            Number of unspent points, or None if parsing fails.
        """
        if not text:
            return None

        # Clean OCR artifacts
        cleaned = text.replace("O", "0").replace("o", "0")
        cleaned = cleaned.replace("l", "1").replace("I", "1")
        cleaned = cleaned.replace(",", "").replace(" ", "")

        # Look for a number after common patterns
        numbers = re.findall(r"\d+", cleaned)
        if numbers:
            # Return the last number found (most likely the point count)
            return int(numbers[-1])
        return None
