"""Combat system: basic attack loop for targeting and killing quest mobs."""

import logging
import time
from typing import Optional

import cv2
import numpy as np

from src.automation.input_controller import InputController
from src.core.player_state import PlayerState
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import MatchResult, TemplateMatcher

logger = logging.getLogger(__name__)

# Enemy health bars in Blox Fruits are red bars above mobs.
# HSV range for detecting the red health bar color.
ENEMY_HP_BAR_HSV_LOW = np.array([0, 100, 100])
ENEMY_HP_BAR_HSV_HIGH = np.array([10, 255, 255])
# Second red range (wraps around in HSV)
ENEMY_HP_BAR_HSV_LOW2 = np.array([170, 100, 100])
ENEMY_HP_BAR_HSV_HIGH2 = np.array([180, 255, 255])

# Minimum width/height for an enemy health bar candidate (at 1920x1080)
MIN_HP_BAR_WIDTH = 30
MIN_HP_BAR_HEIGHT = 3
MAX_HP_BAR_HEIGHT = 15

# Screen regions at 1920x1080 base resolution
# The combat area excludes the HUD borders to avoid false positives
COMBAT_SCAN_REGION = {"x": 200, "y": 100, "w": 1520, "h": 780}

# Timing constants (seconds)
ATTACK_CLICK_INTERVAL = 0.15
COMBO_CLICK_COUNT = 3
TARGET_LOCK_DELAY = 0.2
POST_KILL_DELAY = 0.5
ENEMY_SEARCH_INTERVAL = 0.3
PROGRESS_CHECK_INTERVAL = 5.0


class EnemyTarget:
    """Represents a detected enemy on screen."""

    def __init__(self, x: int, y: int, width: int) -> None:
        """Initialize enemy target.

        Args:
            x: Center X of the enemy's health bar on screen.
            y: Center Y of the enemy's health bar on screen.
            width: Width of the detected health bar in pixels.
        """
        self.x = x
        self.y = y
        self.width = width

    def __repr__(self) -> str:
        return f"EnemyTarget(x={self.x}, y={self.y}, width={self.width})"


class CombatSystem:
    """Targets enemies and executes basic attack combos to kill quest mobs.

    Uses health bar detection above mobs to find enemies, click-based
    targeting, and basic attack combos with proper timing.
    """

    def __init__(
        self,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        player_state: Optional[PlayerState] = None,
        base_resolution: tuple[int, int] = (1920, 1080),
    ) -> None:
        """Initialize combat system.

        Args:
            input_controller: InputController for sending attacks.
            screen_capture: ScreenCapture for reading the screen.
            template_matcher: TemplateMatcher for detecting UI elements.
            player_state: PlayerState for reading HP.
            base_resolution: The resolution UI regions were defined at.
        """
        self._input = input_controller or InputController()
        self._screen = screen_capture or ScreenCapture()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player_state = player_state or PlayerState(self._screen)
        self._base_resolution = base_resolution

    def find_enemy(self, screenshot: Optional[np.ndarray] = None) -> Optional[EnemyTarget]:
        """Detect a nearby enemy by looking for red health bars above mobs.

        Scans the combat area of the screen for red horizontal bars that
        indicate an enemy mob. Returns the closest enemy to screen center.

        Args:
            screenshot: Pre-captured screenshot. Captures a new one if None.

        Returns:
            EnemyTarget with the position of the closest enemy, or None.
        """
        if screenshot is None:
            screenshot = self._screen.capture_full()

        # Crop to combat scan area to avoid HUD false positives
        region = self._scale_region(COMBAT_SCAN_REGION)
        combat_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        # Detect red health bars using HSV color filtering
        hsv = cv2.cvtColor(combat_area, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW, ENEMY_HP_BAR_HSV_HIGH)
        mask2 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW2, ENEMY_HP_BAR_HSV_HIGH2)
        mask = cv2.bitwise_or(mask1, mask2)

        # Find contours of red regions
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: list[EnemyTarget] = []
        scale_x = self._get_scale_x()
        scale_y = self._get_scale_y()
        min_w = int(MIN_HP_BAR_WIDTH * scale_x)
        min_h = int(MIN_HP_BAR_HEIGHT * scale_y)
        max_h = int(MAX_HP_BAR_HEIGHT * scale_y)

        for contour in contours:
            bx, by, bw, bh = cv2.boundingRect(contour)

            # Filter by health bar shape: wide and thin
            if bw < min_w or bh < min_h or bh > max_h:
                continue
            if bw / bh < 3.0:
                continue

            # Convert back to full screen coordinates
            center_x = region["x"] + bx + bw // 2
            center_y = region["y"] + by + bh // 2
            candidates.append(EnemyTarget(center_x, center_y, bw))

        if not candidates:
            return None

        # Return the enemy closest to screen center
        mon = self._screen.monitor
        screen_cx = mon["width"] // 2
        screen_cy = mon["height"] // 2
        closest = min(
            candidates,
            key=lambda e: (e.x - screen_cx) ** 2 + (e.y - screen_cy) ** 2,
        )
        logger.debug("Found %d enemies, closest: %s", len(candidates), closest)
        return closest

    def target_enemy(self, enemy: EnemyTarget) -> None:
        """Move camera/character to face an enemy by clicking on it.

        Clicks slightly below the health bar (on the enemy body) to
        target it.

        Args:
            enemy: The enemy to target.
        """
        # Click on the enemy body (below the health bar)
        body_y = enemy.y + int(30 * self._get_scale_y())
        logger.debug("Targeting enemy at (%d, %d)", enemy.x, body_y)
        self._input.click(enemy.x, body_y)
        time.sleep(TARGET_LOCK_DELAY)

    def basic_attack(self) -> None:
        """Execute a click-based attack combo with proper timing.

        Performs a series of quick left clicks to chain basic melee attacks.
        """
        for _ in range(COMBO_CLICK_COUNT):
            self._input.click(
                self._screen.monitor["width"] // 2,
                self._screen.monitor["height"] // 2,
            )
            time.sleep(ATTACK_CLICK_INTERVAL)

    def is_enemy_dead(self, enemy: EnemyTarget) -> bool:
        """Check if a targeted enemy has been killed.

        Looks for the enemy's health bar at the last known position.
        If the health bar is no longer visible, the enemy is considered dead.

        Args:
            enemy: The enemy to check.

        Returns:
            True if the enemy's health bar is gone (dead), False otherwise.
        """
        screenshot = self._screen.capture_full()

        # Check a small region around where the enemy's health bar was
        scale_x = self._get_scale_x()
        scale_y = self._get_scale_y()
        check_w = int(80 * scale_x)
        check_h = int(30 * scale_y)

        x1 = max(0, enemy.x - check_w // 2)
        y1 = max(0, enemy.y - check_h // 2)
        x2 = min(screenshot.shape[1], enemy.x + check_w // 2)
        y2 = min(screenshot.shape[0], enemy.y + check_h // 2)

        if x2 <= x1 or y2 <= y1:
            return True

        roi = screenshot[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Check if there are still red pixels (health bar) in the region
        mask1 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW, ENEMY_HP_BAR_HSV_HIGH)
        mask2 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW2, ENEMY_HP_BAR_HSV_HIGH2)
        mask = cv2.bitwise_or(mask1, mask2)

        red_pixels = int(np.sum(mask > 0))
        min_pixels = int(MIN_HP_BAR_WIDTH * MIN_HP_BAR_HEIGHT * scale_x * scale_y * 0.3)

        if red_pixels < min_pixels:
            logger.debug("Enemy health bar gone (%d red pixels < %d) — enemy dead", red_pixels, min_pixels)
            return True

        return False

    def combat_loop(
        self,
        required_kills: int,
        progress_callback: Optional[object] = None,
        stop_check: Optional[object] = None,
    ) -> int:
        """Continuously find, target, and attack enemies until kill count is met.

        Args:
            required_kills: Number of enemies to kill.
            progress_callback: Optional callable(current_kills, required_kills)
                invoked after each kill.
            stop_check: Optional callable() -> bool that returns True to abort.

        Returns:
            Total number of enemies killed in this loop.
        """
        kills = 0
        last_progress_check = time.monotonic()
        no_enemy_count = 0
        max_no_enemy_retries = 10

        logger.info("Starting combat loop: %d kills required", required_kills)

        while kills < required_kills:
            # Check for external stop signal
            if stop_check is not None and callable(stop_check) and stop_check():
                logger.info("Combat loop stopped by external signal after %d kills", kills)
                break

            # Find an enemy
            enemy = self.find_enemy()
            if enemy is None:
                no_enemy_count += 1
                if no_enemy_count >= max_no_enemy_retries:
                    logger.warning(
                        "No enemies found after %d attempts — may need to reposition",
                        no_enemy_count,
                    )
                    # Spin the camera to look for enemies
                    self._search_for_enemies()
                    no_enemy_count = 0
                else:
                    time.sleep(ENEMY_SEARCH_INTERVAL)
                continue

            no_enemy_count = 0

            # Target and attack the enemy
            self.target_enemy(enemy)

            # Attack until enemy is dead or we've been attacking too long
            attack_start = time.monotonic()
            max_attack_duration = 30.0  # seconds per enemy

            while time.monotonic() - attack_start < max_attack_duration:
                self.basic_attack()

                if self.is_enemy_dead(enemy):
                    kills += 1
                    logger.info("Enemy killed! (%d/%d)", kills, required_kills)
                    time.sleep(POST_KILL_DELAY)

                    if progress_callback is not None and callable(progress_callback):
                        progress_callback(kills, required_kills)
                    break

                # Check for external stop
                if stop_check is not None and callable(stop_check) and stop_check():
                    break
            else:
                # Timed out attacking this enemy — move on
                logger.warning("Attack timed out on enemy at (%d, %d)", enemy.x, enemy.y)

            # Periodic quest progress check via OCR
            now = time.monotonic()
            if now - last_progress_check >= PROGRESS_CHECK_INTERVAL:
                last_progress_check = now
                logger.debug("Combat progress: %d/%d kills", kills, required_kills)

        logger.info("Combat loop finished: %d kills", kills)
        return kills

    def _search_for_enemies(self) -> None:
        """Spin the camera around to search for enemies when none are visible.

        Moves the mouse to rotate the camera and walks forward briefly
        to cover more ground.
        """
        logger.debug("Searching for enemies — rotating camera")
        mon = self._screen.monitor
        center_x = mon["width"] // 2
        center_y = mon["height"] // 2

        # Rotate camera by dragging right
        self._input.drag(
            center_x, center_y,
            center_x + int(300 * self._get_scale_x()), center_y,
            duration=0.3,
        )
        time.sleep(0.2)

        # Walk forward briefly
        self._input.key_hold("w", 0.5)
        time.sleep(0.2)

    def _scale_region(self, region: dict[str, int]) -> dict[str, int]:
        """Scale a UI region from base resolution to actual screen resolution.

        Args:
            region: Dict with keys x, y, w, h at base resolution.

        Returns:
            Scaled region dict.
        """
        sx = self._get_scale_x()
        sy = self._get_scale_y()
        return {
            "x": int(region["x"] * sx),
            "y": int(region["y"] * sy),
            "w": int(region["w"] * sx),
            "h": int(region["h"] * sy),
        }

    def _get_scale_x(self) -> float:
        """Get horizontal scale factor from base to actual resolution."""
        return self._screen.monitor["width"] / self._base_resolution[0]

    def _get_scale_y(self) -> float:
        """Get vertical scale factor from base to actual resolution."""
        return self._screen.monitor["height"] / self._base_resolution[1]
