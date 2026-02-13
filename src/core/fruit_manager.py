"""Fruit collection and management: detects Devil Fruit spawns, picks them up, and equips higher-tier ones."""

import json
import logging
import os
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.core.player_state import PlayerState
from src.navigation.navigator import Navigator
from src.vision.ocr_reader import OCRReader
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# How long to spend walking toward a fruit before giving up (seconds)
FRUIT_PICKUP_TIMEOUT = 15.0

# Templates for detecting Devil Fruits on the ground
FRUIT_TEMPLATES = ["devil_fruit", "fruit_spawn", "fruit_glow"]

# Inventory key in Blox Fruits
INVENTORY_KEY = "b"

# Delay for inventory open/close animation (seconds)
INVENTORY_OPEN_DELAY = 0.8
INVENTORY_CLOSE_DELAY = 0.5

# Inventory fruit name region at 1920x1080 (center area where fruit details show)
INVENTORY_FRUIT_REGION = {"x": 700, "y": 300, "w": 520, "h": 50}

# Equip button region at 1920x1080 (below the fruit detail panel)
EQUIP_BUTTON_REGION = {"x": 850, "y": 500, "w": 200, "h": 50}


class FruitManager:
    """Detects Devil Fruit spawns on the ground, picks them up, and equips higher-tier ones.

    Loads the fruit tier list from config/settings.json and compares any
    found fruit against the currently equipped one to decide whether to equip.
    """

    def __init__(
        self,
        player_state: Optional[PlayerState] = None,
        navigator: Optional[Navigator] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        input_controller: Optional[InputController] = None,
        ocr_reader: Optional[OCRReader] = None,
        config_path: Optional[str] = None,
    ) -> None:
        """Initialize the fruit manager.

        Args:
            player_state: PlayerState for reading equipped fruit.
            navigator: Navigator for walking to fruits.
            screen_capture: ScreenCapture for taking screenshots.
            template_matcher: TemplateMatcher for detecting fruit spawns.
            input_controller: InputController for sending inputs.
            ocr_reader: OCRReader for reading fruit names.
            config_path: Path to settings.json. Auto-detected if None.
        """
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player_state = player_state or PlayerState(self._screen)
        self._navigator = navigator or Navigator(
            self._input, self._screen, self._matcher,
        )
        self._ocr = ocr_reader or OCRReader(self._screen)

        self._fruit_tiers: list[str] = []
        self._load_config(config_path)

        self._base_resolution = (1920, 1080)

    def _load_config(self, config_path: Optional[str]) -> None:
        """Load fruit tier list from settings.json.

        Args:
            config_path: Path to settings.json, or None to auto-detect.
        """
        if config_path is None:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            config_path = os.path.join(project_root, "config", "settings.json")

        try:
            with open(config_path, "r") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("Could not load config from %s: %s", config_path, e)
            return

        tiers = data.get("fruit_tiers", [])
        if isinstance(tiers, list):
            self._fruit_tiers = [str(t) for t in tiers]
            logger.info("Loaded %d fruit tiers from config", len(self._fruit_tiers))

    @property
    def fruit_tiers(self) -> list[str]:
        """The fruit tier list, ordered from best (index 0) to worst."""
        return list(self._fruit_tiers)

    def set_fruit_tiers(self, tiers: list[str]) -> None:
        """Update the fruit tier list at runtime.

        Args:
            tiers: Ordered list of fruit names from best (index 0) to worst.
        """
        self._fruit_tiers = [str(t) for t in tiers]
        logger.info("Fruit tiers updated: %d entries", len(self._fruit_tiers))

    # ── Fruit Spawn Detection ────────────────────────────────────

    def detect_fruit_spawn(self) -> Optional[tuple[int, int]]:
        """Check the screen for a Devil Fruit on the ground.

        Devil Fruits have a distinct glow/shape that can be detected via
        template matching.

        Returns:
            (x, y) screen coordinates of the detected fruit, or None.
        """
        screenshot = self._screen.capture_full()

        for template_name in FRUIT_TEMPLATES:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info(
                    "Devil Fruit detected on ground at (%d, %d) via '%s'",
                    match.x, match.y, template_name,
                )
                return (match.x, match.y)

        return None

    # ── Fruit Pickup ─────────────────────────────────────────────

    def pick_up_fruit(self, fruit_pos: tuple[int, int]) -> bool:
        """Walk to a fruit on the ground and pick it up.

        Args:
            fruit_pos: (x, y) screen coordinates of the fruit.

        Returns:
            True if the fruit was picked up (interact succeeded), False otherwise.
        """
        logger.info("Walking to fruit at (%d, %d)", fruit_pos[0], fruit_pos[1])

        reached = self._navigator.walk_to_npc(fruit_pos, timeout=FRUIT_PICKUP_TIMEOUT)
        if not reached:
            logger.warning("Could not reach fruit at (%d, %d)", fruit_pos[0], fruit_pos[1])
            return False

        # Press interact to pick up
        self._input.key_press("e")
        time.sleep(0.5)

        logger.info("Fruit pickup attempted at (%d, %d)", fruit_pos[0], fruit_pos[1])
        return True

    # ── Fruit Tier Comparison ────────────────────────────────────

    def get_fruit_tier(self, fruit_name: str) -> int:
        """Get the tier rank of a fruit (lower index = better).

        Args:
            fruit_name: Name of the fruit to look up.

        Returns:
            Index in the tier list (0 = best), or a large number if not found.
        """
        name_lower = fruit_name.lower().strip()
        for i, tier_fruit in enumerate(self._fruit_tiers):
            if tier_fruit.lower() == name_lower:
                return i
        # Unknown fruit — treat as lowest tier
        return len(self._fruit_tiers)

    def is_better_fruit(self, new_fruit: str, current_fruit: str) -> bool:
        """Check if a new fruit is better than the currently equipped one.

        Args:
            new_fruit: Name of the new fruit found.
            current_fruit: Name of the currently equipped fruit.

        Returns:
            True if the new fruit ranks higher (lower index) in the tier list.
        """
        if not current_fruit:
            # No fruit equipped — any fruit is better
            return True

        new_tier = self.get_fruit_tier(new_fruit)
        current_tier = self.get_fruit_tier(current_fruit)
        return new_tier < current_tier

    # ── Fruit Equipment ──────────────────────────────────────────

    def equip_fruit(self, fruit_name: str) -> bool:
        """Open inventory and equip a fruit by name.

        Opens the inventory menu, finds the fruit, and clicks the equip button.

        Args:
            fruit_name: Name of the fruit to equip.

        Returns:
            True if equip was attempted successfully, False otherwise.
        """
        logger.info("Attempting to equip fruit: %s", fruit_name)

        # Open inventory
        self._input.key_press(INVENTORY_KEY)
        time.sleep(INVENTORY_OPEN_DELAY)

        # Look for the fruit in the inventory via template or OCR
        screenshot = self._screen.capture_full()

        # Try template matching for the fruit icon
        fruit_template = "fruit_" + fruit_name.lower().replace(" ", "_").replace("-", "_")
        fruit_found = False
        try:
            match = self._matcher.find(fruit_template, screenshot, threshold=0.6)
            if match is not None:
                logger.info("Found fruit icon '%s' at (%d, %d)", fruit_template, match.x, match.y)
                self._input.click(match.x, match.y)
                time.sleep(0.3)
                fruit_found = True
        except FileNotFoundError:
            pass

        if not fruit_found:
            # Fallback: look for the equip button directly (fruit may already be selected)
            logger.debug("Fruit template not found, looking for equip button directly")

        # Click equip button
        screenshot = self._screen.capture_full()
        equip_match = self._matcher.find("equip_button", screenshot, threshold=0.6)
        if equip_match is not None:
            logger.info("Clicking equip button at (%d, %d)", equip_match.x, equip_match.y)
            self._input.click(equip_match.x, equip_match.y)
            time.sleep(0.5)
        else:
            # Fallback: click the equip button region
            region = self._scale_region(EQUIP_BUTTON_REGION)
            center_x = region["x"] + region["w"] // 2
            center_y = region["y"] + region["h"] // 2
            logger.debug("Clicking equip region center (%d, %d)", center_x, center_y)
            self._input.click(center_x, center_y)
            time.sleep(0.5)

        # Close inventory
        self._input.key_press(INVENTORY_KEY)
        time.sleep(INVENTORY_CLOSE_DELAY)

        # Verify by checking equipped fruit
        self._player_state.update()
        equipped = self._player_state.equipped_fruit.lower()
        if fruit_name.lower() in equipped or equipped in fruit_name.lower():
            logger.info("Successfully equipped %s", fruit_name)
            return True

        logger.warning("Could not verify equip of %s (currently equipped: %s)",
                        fruit_name, self._player_state.equipped_fruit)
        return False

    # ── High-Level: Collect and Evaluate ─────────────────────────

    def collect_and_evaluate(self) -> bool:
        """Detect a fruit, pick it up, and equip it if it's better than current.

        This is the main entry point for fruit management. It:
        1. Checks screen for fruit spawns
        2. Walks to and picks up the fruit
        3. Reads the fruit name from pickup notification or inventory
        4. Compares against currently equipped fruit
        5. Equips if better

        Returns:
            True if a fruit was found and collected, False if no fruit was detected.
        """
        fruit_pos = self.detect_fruit_spawn()
        if fruit_pos is None:
            return False

        # Pick up the fruit
        if not self.pick_up_fruit(fruit_pos):
            return False

        # Read the name of the fruit we just picked up
        fruit_name = self._read_pickup_notification()
        if not fruit_name:
            logger.warning("Could not read fruit name after pickup")
            return True  # We picked something up, just can't identify it

        logger.info("Picked up fruit: %s", fruit_name)

        # Compare with currently equipped fruit
        current_fruit = self._player_state.equipped_fruit
        if self.is_better_fruit(fruit_name, current_fruit):
            logger.info(
                "New fruit '%s' is better than current '%s' — equipping",
                fruit_name, current_fruit,
            )
            self.equip_fruit(fruit_name)
        else:
            logger.info(
                "New fruit '%s' is not better than current '%s' — keeping current",
                fruit_name, current_fruit,
            )

        return True

    # ── Internal Helpers ─────────────────────────────────────────

    def _read_pickup_notification(self) -> str:
        """Read the fruit name from the pickup notification on screen.

        After picking up a fruit, a notification appears showing the fruit name.
        This reads that text via OCR.

        Returns:
            The fruit name, or empty string if not readable.
        """
        # Wait briefly for the notification to appear
        time.sleep(0.5)
        screenshot = self._screen.capture_full()

        # The pickup notification typically appears in the center of the screen
        region = self._scale_region(INVENTORY_FRUIT_REGION)
        notif_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        text = self._ocr.read_text_from_image(notif_area).strip()
        if not text:
            return ""

        # Try to match the OCR text to a known fruit name
        return self._match_fruit_name(text)

    def _match_fruit_name(self, text: str) -> str:
        """Match OCR text to a known fruit name from the tier list.

        Args:
            text: Raw OCR text that may contain a fruit name.

        Returns:
            The matched fruit name, or the raw text if no match found.
        """
        text_lower = text.lower()
        for fruit in self._fruit_tiers:
            if fruit.lower() in text_lower:
                return fruit

        # No match found — return cleaned text as-is
        return text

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
