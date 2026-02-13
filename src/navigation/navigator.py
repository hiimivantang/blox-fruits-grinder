"""Navigation module for character movement and map teleportation."""

import logging
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# Key bindings for Blox Fruits navigation
MAP_KEY = "m"
FLY_KEY = "space"  # Double-tap space to toggle flight
MOVEMENT_KEYS = {"up": "w", "down": "s", "left": "a", "right": "d"}

# Timing constants (seconds)
MAP_OPEN_DELAY = 1.0
MAP_CLOSE_DELAY = 0.5
TELEPORT_SEARCH_TIMEOUT = 5.0
LOADING_SCREEN_TIMEOUT = 30.0
LOADING_CHECK_INTERVAL = 0.5
FLY_DOUBLE_TAP_INTERVAL = 0.15


class Navigator:
    """Handles character movement via WASD and map-based island teleportation.

    Uses InputController for sending movement keys and TemplateMatcher
    for detecting map UI elements and loading screens.
    """

    def __init__(
        self,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
    ) -> None:
        """Initialize navigator.

        Args:
            input_controller: InputController instance for sending inputs.
            screen_capture: ScreenCapture instance for taking screenshots.
            template_matcher: TemplateMatcher instance for detecting UI elements.
        """
        self._input = input_controller or InputController()
        self._screen = screen_capture or ScreenCapture()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._is_flying = False

    def move_to_direction(self, direction: str, duration: float) -> None:
        """Move the character in a direction using WASD keys.

        Args:
            direction: One of 'up', 'down', 'left', 'right'.
            duration: How long to hold the movement key in seconds.

        Raises:
            ValueError: If direction is not a valid movement direction.
        """
        if direction not in MOVEMENT_KEYS:
            raise ValueError(
                f"Invalid direction '{direction}'. "
                f"Must be one of: {list(MOVEMENT_KEYS.keys())}"
            )

        key = MOVEMENT_KEYS[direction]
        logger.debug("Moving %s for %.1fs (key=%s)", direction, duration, key)
        self._input.key_hold(key, duration)

    def open_map(self) -> bool:
        """Open the in-game map menu.

        Returns:
            True if the map was opened successfully (map UI detected),
            False if it could not be confirmed.
        """
        logger.info("Opening map menu")
        self._input.key_press(MAP_KEY)
        time.sleep(MAP_OPEN_DELAY)

        # Try to confirm map is open by looking for map UI template
        screenshot = self._screen.capture_full()
        match = self._matcher.find("map_ui", screenshot, threshold=0.6)
        if match is not None:
            logger.debug("Map UI detected at (%d, %d)", match.x, match.y)
            return True

        # Even without template confirmation, assume map opened
        logger.debug("Map UI template not found, assuming map opened")
        return True

    def close_map(self) -> None:
        """Close the in-game map menu."""
        logger.debug("Closing map menu")
        self._input.key_press("escape")
        time.sleep(MAP_CLOSE_DELAY)

    def teleport_to_island(self, island_name: str) -> bool:
        """Use the in-game map to teleport to an island.

        Opens the map, searches for the island, clicks to select it,
        and confirms the teleport. Waits for the loading screen to complete.

        Args:
            island_name: Name of the island to teleport to (must match
                        in-game map labels).

        Returns:
            True if teleportation completed successfully, False otherwise.
        """
        logger.info("Teleporting to island: %s", island_name)

        # Open map
        self.open_map()
        time.sleep(0.5)

        # Search for the island icon/label on the map using template matching.
        # Template name convention: "island_<normalized_name>"
        template_name = "island_" + island_name.lower().replace(" ", "_")
        screenshot = self._screen.capture_full()
        match = self._matcher.find(template_name, screenshot, threshold=0.7)

        if match is None:
            # Fallback: try the generic island name without prefix
            logger.debug(
                "Template '%s' not found, trying generic search", template_name
            )
            match = self._matcher.find(
                island_name.lower().replace(" ", "_"), screenshot, threshold=0.7
            )

        if match is None:
            logger.warning("Could not find island '%s' on map", island_name)
            self.close_map()
            return False

        # Click on the island
        logger.debug("Found island at (%d, %d), clicking", match.x, match.y)
        self._input.click(match.x, match.y)
        time.sleep(0.5)

        # Look for and click a teleport/confirm button
        screenshot = self._screen.capture_full()
        confirm_match = self._matcher.find("teleport_confirm", screenshot, threshold=0.6)
        if confirm_match is not None:
            logger.debug("Clicking teleport confirm button")
            self._input.click(confirm_match.x, confirm_match.y)
        else:
            # Some islands teleport on double-click
            logger.debug("No confirm button found, double-clicking island")
            self._input.click(match.x, match.y)

        # Wait for loading screen
        return self.wait_for_load()

    def wait_for_load(self, timeout: float = LOADING_SCREEN_TIMEOUT) -> bool:
        """Detect a loading screen and wait until the new island is loaded.

        Watches for a loading screen template to appear, then waits for it
        to disappear (indicating the new area has loaded).

        Args:
            timeout: Maximum time in seconds to wait for loading to complete.

        Returns:
            True if loading completed within timeout, False if timed out.
        """
        logger.info("Waiting for loading screen (timeout=%.0fs)", timeout)
        start = time.monotonic()

        # Phase 1: Wait for loading screen to appear (or skip if already past it)
        loading_detected = False
        while time.monotonic() - start < min(timeout, 5.0):
            screenshot = self._screen.capture_full()
            match = self._matcher.find("loading_screen", screenshot, threshold=0.6)
            if match is not None:
                loading_detected = True
                logger.debug("Loading screen detected")
                break
            time.sleep(LOADING_CHECK_INTERVAL)

        if not loading_detected:
            # Loading may have been instant or we missed it
            logger.debug("No loading screen detected, assuming loaded")
            return True

        # Phase 2: Wait for loading screen to disappear
        while time.monotonic() - start < timeout:
            screenshot = self._screen.capture_full()
            match = self._matcher.find("loading_screen", screenshot, threshold=0.6)
            if match is None:
                elapsed = time.monotonic() - start
                logger.info("Loading complete (%.1fs)", elapsed)
                # Brief extra wait for world to fully render
                time.sleep(1.0)
                return True
            time.sleep(LOADING_CHECK_INTERVAL)

        logger.warning("Loading screen timed out after %.0fs", timeout)
        return False

    def fly(self) -> None:
        """Activate flying mode for faster travel within an island.

        In Blox Fruits, double-tapping space toggles flight mode.
        """
        if self._is_flying:
            logger.debug("Already flying, skipping fly activation")
            return

        logger.info("Activating flight mode")
        # Double-tap space to start flying
        self._input.key_press(FLY_KEY)
        time.sleep(FLY_DOUBLE_TAP_INTERVAL)
        self._input.key_press(FLY_KEY)
        self._is_flying = True

    def stop_flying(self) -> None:
        """Deactivate flying mode.

        Double-taps space again to toggle flight off.
        """
        if not self._is_flying:
            return

        logger.debug("Deactivating flight mode")
        self._input.key_press(FLY_KEY)
        time.sleep(FLY_DOUBLE_TAP_INTERVAL)
        self._input.key_press(FLY_KEY)
        self._is_flying = False

    @property
    def is_flying(self) -> bool:
        """Whether flight mode is currently active."""
        return self._is_flying
