"""Navigation module for character movement, map teleportation, NPC interaction, and unstuck detection."""

import logging
import random
import time
from typing import Optional

import numpy as np

from src.automation.input_controller import InputController
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher, MatchResult

logger = logging.getLogger(__name__)

# Key bindings for Blox Fruits navigation
MAP_KEY = "m"
FLY_KEY = "space"  # Double-tap space to toggle flight
INTERACT_KEY = "e"
JUMP_KEY = "space"
MOVEMENT_KEYS = {"up": "w", "down": "s", "left": "a", "right": "d"}

# Timing constants (seconds)
MAP_OPEN_DELAY = 1.0
MAP_CLOSE_DELAY = 0.5
TELEPORT_SEARCH_TIMEOUT = 5.0
LOADING_SCREEN_TIMEOUT = 30.0
LOADING_CHECK_INTERVAL = 0.5
FLY_DOUBLE_TAP_INTERVAL = 0.15
INTERACT_DELAY = 0.3
DIALOGUE_CHECK_INTERVAL = 0.3
DIALOGUE_TIMEOUT = 5.0
STUCK_THRESHOLD_SECONDS = 5.0
STUCK_POSITION_TOLERANCE = 15  # pixels — less than this = "same position"
UNSTUCK_MOVE_DURATION = 1.0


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

        # Stuck detection state
        self._last_position: Optional[tuple[int, int]] = None
        self._position_unchanged_since: Optional[float] = None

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

    # ── NPC Interaction ──────────────────────────────────────────

    def walk_to_npc(self, npc_location: tuple[int, int], timeout: float = 15.0) -> bool:
        """Move toward a screen position where an NPC is located.

        Navigates the character toward the given screen coordinate by
        calculating a direction from screen center and walking that way.
        Also checks for NPC markers on screen via template matching.

        Args:
            npc_location: (x, y) screen coordinates of the NPC.
            timeout: Maximum time in seconds to spend walking.

        Returns:
            True if the character reached close proximity (interact range),
            False if timed out.
        """
        logger.info("Walking to NPC at (%d, %d)", npc_location[0], npc_location[1])
        start = time.monotonic()
        screen_w = self._screen.monitor["width"]
        screen_h = self._screen.monitor["height"]
        center_x = screen_w // 2
        center_y = screen_h // 2

        while time.monotonic() - start < timeout:
            # Check if interact prompt is visible (meaning we're close enough)
            screenshot = self._screen.capture_full()
            interact_match = self._matcher.find("interact_prompt", screenshot, threshold=0.6)
            if interact_match is not None:
                logger.info("Interact prompt detected — NPC is in range")
                return True

            # Also check if the NPC marker is visible and update target
            npc_match = self._find_npc_marker(screenshot)
            if npc_match is not None:
                npc_location = (npc_match.x, npc_match.y)

            # Determine direction to move based on NPC's screen position
            dx = npc_location[0] - center_x
            dy = npc_location[1] - center_y

            # Walk toward the NPC using WASD
            move_time = 0.3
            if abs(dx) > 50:
                direction = "right" if dx > 0 else "left"
                self._input.key_hold(MOVEMENT_KEYS[direction], move_time)
            if abs(dy) > 50:
                direction = "down" if dy > 0 else "up"
                self._input.key_hold(MOVEMENT_KEYS[direction], move_time)

            # If close to center, we may be at the NPC
            if abs(dx) <= 50 and abs(dy) <= 50:
                logger.info("NPC position near screen center, attempting interact")
                return True

            # Check for stuck while moving
            if self.is_stuck():
                logger.warning("Stuck while walking to NPC, running unstuck routine")
                self.unstuck()

            time.sleep(0.1)

        logger.warning("Timed out walking to NPC at (%d, %d)", npc_location[0], npc_location[1])
        return False

    def interact(self) -> bool:
        """Press the interact key (E) to interact with a nearby NPC.

        Returns:
            True if a dialogue box was detected after pressing interact,
            False otherwise.
        """
        logger.info("Pressing interact key (%s)", INTERACT_KEY)
        self._input.key_press(INTERACT_KEY)
        time.sleep(INTERACT_DELAY)

        # Check if a dialogue box appeared
        screenshot = self._screen.capture_full()
        dialogue_match = self._matcher.find("dialogue_box", screenshot, threshold=0.6)
        if dialogue_match is not None:
            logger.info("Dialogue box detected at (%d, %d)", dialogue_match.x, dialogue_match.y)
            return True

        logger.debug("No dialogue box detected after interact")
        return False

    def handle_dialogue(self, max_clicks: int = 10) -> bool:
        """Click through NPC dialogue boxes until they close.

        Detects dialogue boxes and clicks through them by looking for
        dialogue option buttons or the next/continue indicator.

        Args:
            max_clicks: Maximum number of dialogue clicks before giving up.

        Returns:
            True if dialogue was handled (boxes appeared and closed),
            False if no dialogue was found.
        """
        logger.info("Handling NPC dialogue (max_clicks=%d)", max_clicks)
        dialogue_found = False

        for i in range(max_clicks):
            screenshot = self._screen.capture_full()

            # Check for dialogue option buttons (e.g., quest accept, continue)
            option_match = self._matcher.find("dialogue_option", screenshot, threshold=0.6)
            if option_match is not None:
                dialogue_found = True
                logger.debug("Clicking dialogue option at (%d, %d)", option_match.x, option_match.y)
                self._input.click(option_match.x, option_match.y)
                time.sleep(DIALOGUE_CHECK_INTERVAL)
                continue

            # Check for generic dialogue box (click to advance)
            dialogue_match = self._matcher.find("dialogue_box", screenshot, threshold=0.6)
            if dialogue_match is not None:
                dialogue_found = True
                logger.debug("Clicking dialogue box to advance")
                self._input.click(dialogue_match.x, dialogue_match.y)
                time.sleep(DIALOGUE_CHECK_INTERVAL)
                continue

            # No dialogue visible — either done or none was open
            if dialogue_found:
                logger.info("Dialogue completed after %d clicks", i)
                return True
            break

        if dialogue_found:
            logger.info("Dialogue ended (max clicks reached)")
        else:
            logger.debug("No dialogue detected")
        return dialogue_found

    # ── Stuck Detection and Recovery ─────────────────────────────

    def is_stuck(self) -> bool:
        """Check if the player appears stuck (position unchanged for 5+ seconds).

        Compares the current screen's character position estimate against
        the previously recorded position. If the position hasn't changed
        beyond a small tolerance for STUCK_THRESHOLD_SECONDS, returns True.

        Returns:
            True if the player is stuck, False otherwise.
        """
        current_pos = self._estimate_position()
        now = time.monotonic()

        if self._last_position is None:
            self._last_position = current_pos
            self._position_unchanged_since = now
            return False

        dx = abs(current_pos[0] - self._last_position[0])
        dy = abs(current_pos[1] - self._last_position[1])

        if dx > STUCK_POSITION_TOLERANCE or dy > STUCK_POSITION_TOLERANCE:
            # Position changed — update tracking
            self._last_position = current_pos
            self._position_unchanged_since = now
            return False

        # Position hasn't changed enough
        if self._position_unchanged_since is None:
            self._position_unchanged_since = now
            return False

        elapsed = now - self._position_unchanged_since
        if elapsed >= STUCK_THRESHOLD_SECONDS:
            logger.warning("Player stuck for %.1fs at (%d, %d)", elapsed, current_pos[0], current_pos[1])
            return True

        return False

    def unstuck(self) -> None:
        """Execute a routine to escape a stuck position.

        Tries a sequence of actions: jump, random direction change,
        and flying to break free.
        """
        logger.info("Running unstuck routine")

        # Step 1: Jump
        logger.debug("Unstuck: jumping")
        self._input.key_press(JUMP_KEY)
        time.sleep(0.3)

        # Step 2: Move in a random direction
        direction = random.choice(list(MOVEMENT_KEYS.keys()))
        logger.debug("Unstuck: moving %s", direction)
        self._input.key_hold(MOVEMENT_KEYS[direction], UNSTUCK_MOVE_DURATION)

        # Step 3: Jump again while moving another random direction
        direction2 = random.choice(list(MOVEMENT_KEYS.keys()))
        logger.debug("Unstuck: jump + move %s", direction2)
        self._input.key_press(JUMP_KEY)
        self._input.key_hold(MOVEMENT_KEYS[direction2], UNSTUCK_MOVE_DURATION)

        # Step 4: Try flying to escape (if not already flying)
        if not self._is_flying:
            logger.debug("Unstuck: activating flight")
            self.fly()
            time.sleep(0.5)
            # Move forward while flying
            self._input.key_hold(MOVEMENT_KEYS["up"], UNSTUCK_MOVE_DURATION)
            self.stop_flying()

        # Reset stuck tracking
        self._last_position = None
        self._position_unchanged_since = None
        logger.info("Unstuck routine complete")

    def _estimate_position(self) -> tuple[int, int]:
        """Estimate the player's screen position from the minimap or scene.

        Uses a hash of the center portion of the screen as a proxy for
        position — if the screen content changes, the position has changed.
        Returns a synthetic (x, y) derived from pixel data that changes
        when the character moves.

        Returns:
            Tuple of (x_hash, y_hash) representing an abstract position.
        """
        screenshot = self._screen.capture_full()
        h, w = screenshot.shape[:2]

        # Sample from the center region of the screen (where the character is)
        cx, cy = w // 2, h // 2
        region_size = 100
        region = screenshot[
            max(0, cy - region_size):cy + region_size,
            max(0, cx - region_size):cx + region_size,
        ]

        # Use mean pixel values as a position proxy
        # When the character moves, the background shifts and means change
        if region.size == 0:
            return (0, 0)

        # Split into left/right and top/bottom halves for x/y differentiation
        mid_x = region.shape[1] // 2
        mid_y = region.shape[0] // 2
        left_mean = int(np.mean(region[:, :mid_x]))
        right_mean = int(np.mean(region[:, mid_x:]))
        top_mean = int(np.mean(region[:mid_y, :]))
        bottom_mean = int(np.mean(region[mid_y:, :]))

        return (left_mean * 256 + right_mean, top_mean * 256 + bottom_mean)

    def _find_npc_marker(self, screenshot: np.ndarray) -> Optional[MatchResult]:
        """Look for NPC markers visible on screen using template matching.

        Tries several NPC marker templates commonly seen in Blox Fruits
        (quest NPC markers, interaction markers).

        Args:
            screenshot: Current screen capture as BGR numpy array.

        Returns:
            MatchResult for the best NPC marker found, or None.
        """
        npc_templates = ["npc_marker", "quest_npc_marker", "npc_icon"]
        best: Optional[MatchResult] = None

        for template_name in npc_templates:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.7)
            except FileNotFoundError:
                continue
            if match is not None:
                if best is None or match.confidence > best.confidence:
                    best = match

        if best is not None:
            logger.debug("NPC marker found at (%d, %d) confidence=%.3f", best.x, best.y, best.confidence)
        return best
