"""Combat system: attacks, fruit abilities, death handling, and healing."""

import json
import logging
import os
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

# Ability slot keys in Blox Fruits (Z, X, C, V for fruit abilities, F for special)
DEFAULT_ABILITY_KEYS = ["z", "x", "c", "v", "f"]

# Default cooldowns per ability slot (seconds). These are conservative estimates;
# actual cooldowns vary by fruit type but most abilities are 4-8s.
DEFAULT_ABILITY_COOLDOWNS = [4.0, 5.0, 6.0, 8.0, 10.0]

# Death/respawn detection
DEATH_SCREEN_CHECK_INTERVAL = 1.0
RESPAWN_WAIT_TIMEOUT = 15.0

# HP thresholds
DEFAULT_LOW_HP_THRESHOLD = 0.30

# Aggro management
MAX_NEARBY_ENEMIES = 4
REPOSITION_DISTANCE_DURATION = 1.5  # seconds of walking to reposition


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
    """Targets enemies and executes attacks using basic combos and fruit abilities.

    Handles ability cooldown tracking, death detection and respawn,
    low HP healing/retreat, and aggro management.
    """

    def __init__(
        self,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        player_state: Optional[PlayerState] = None,
        base_resolution: tuple[int, int] = (1920, 1080),
        config_path: Optional[str] = None,
    ) -> None:
        """Initialize combat system.

        Args:
            input_controller: InputController for sending attacks.
            screen_capture: ScreenCapture for reading the screen.
            template_matcher: TemplateMatcher for detecting UI elements.
            player_state: PlayerState for reading HP.
            base_resolution: The resolution UI regions were defined at.
            config_path: Path to settings.json. Auto-detected if None.
        """
        self._input = input_controller or InputController()
        self._screen = screen_capture or ScreenCapture()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player_state = player_state or PlayerState(self._screen)
        self._base_resolution = base_resolution

        # Load combat config
        combat_cfg = self._load_combat_config(config_path)
        raw_keys = combat_cfg.get("ability_keys", DEFAULT_ABILITY_KEYS)
        self._ability_keys: list[str] = list(raw_keys) if isinstance(raw_keys, list) else DEFAULT_ABILITY_KEYS
        raw_threshold = combat_cfg.get("low_hp_threshold", DEFAULT_LOW_HP_THRESHOLD)
        self._low_hp_threshold: float = float(raw_threshold) if isinstance(raw_threshold, (int, float)) else DEFAULT_LOW_HP_THRESHOLD

        # Cooldown tracking: maps ability index -> time when ability becomes available
        self._ability_ready_at: dict[int, float] = {}
        self._ability_cooldowns: list[float] = DEFAULT_ABILITY_COOLDOWNS[: len(self._ability_keys)]

    @staticmethod
    def _load_combat_config(config_path: Optional[str]) -> dict[str, object]:
        """Load combat section from settings.json.

        Args:
            config_path: Path to settings.json, or None to auto-detect.

        Returns:
            The 'combat' dict from settings, or empty dict on failure.
        """
        if config_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_path = os.path.join(project_root, "config", "settings.json")
        try:
            with open(config_path, "r") as f:
                data = json.load(f)
            return dict(data.get("combat", {}))
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            logger.warning("Could not load combat config from %s, using defaults", config_path)
            return {}

    # ── Enemy Detection ──────────────────────────────────────────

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

    def find_all_enemies(self, screenshot: Optional[np.ndarray] = None) -> list[EnemyTarget]:
        """Detect all visible enemies by looking for red health bars.

        Args:
            screenshot: Pre-captured screenshot. Captures a new one if None.

        Returns:
            List of all detected EnemyTarget objects.
        """
        if screenshot is None:
            screenshot = self._screen.capture_full()

        region = self._scale_region(COMBAT_SCAN_REGION)
        combat_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        hsv = cv2.cvtColor(combat_area, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW, ENEMY_HP_BAR_HSV_HIGH)
        mask2 = cv2.inRange(hsv, ENEMY_HP_BAR_HSV_LOW2, ENEMY_HP_BAR_HSV_HIGH2)
        mask = cv2.bitwise_or(mask1, mask2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        enemies: list[EnemyTarget] = []
        scale_x = self._get_scale_x()
        scale_y = self._get_scale_y()
        min_w = int(MIN_HP_BAR_WIDTH * scale_x)
        min_h = int(MIN_HP_BAR_HEIGHT * scale_y)
        max_h = int(MAX_HP_BAR_HEIGHT * scale_y)

        for contour in contours:
            bx, by, bw, bh = cv2.boundingRect(contour)
            if bw < min_w or bh < min_h or bh > max_h:
                continue
            if bw / bh < 3.0:
                continue
            center_x = region["x"] + bx + bw // 2
            center_y = region["y"] + by + bh // 2
            enemies.append(EnemyTarget(center_x, center_y, bw))

        return enemies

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

    # ── Basic Attacks ────────────────────────────────────────────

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

    # ── Fruit Abilities ──────────────────────────────────────────

    def use_ability(self, slot: int) -> bool:
        """Press an ability key if the ability is off cooldown.

        Args:
            slot: Ability slot index (0-4 corresponding to Z, X, C, V, F).

        Returns:
            True if the ability was used, False if on cooldown or invalid slot.
        """
        if slot < 0 or slot >= len(self._ability_keys):
            logger.warning("Invalid ability slot %d (max %d)", slot, len(self._ability_keys) - 1)
            return False

        now = time.monotonic()
        ready_at = self._ability_ready_at.get(slot, 0.0)
        if now < ready_at:
            remaining = ready_at - now
            logger.debug("Ability %d (%s) on cooldown (%.1fs remaining)",
                         slot, self._ability_keys[slot], remaining)
            return False

        key = self._ability_keys[slot]
        logger.debug("Using ability %d (key=%s)", slot, key)
        self._input.key_press(key)

        # Set cooldown
        cooldown = self._ability_cooldowns[slot] if slot < len(self._ability_cooldowns) else 5.0
        self._ability_ready_at[slot] = now + cooldown
        return True

    def combat_rotation(self) -> None:
        """Execute a combat rotation weaving basic attacks with abilities.

        Uses any available abilities (off cooldown) between basic attack
        combos for maximum damage output.
        """
        # Try to use abilities that are off cooldown (prioritize lower slots first)
        ability_used = False
        for slot in range(len(self._ability_keys)):
            if self.use_ability(slot):
                ability_used = True
                time.sleep(0.3)  # Brief delay after ability animation
                break  # One ability per rotation cycle to avoid animation locking

        # Always follow up with basic attacks
        self.basic_attack()

        if ability_used:
            logger.debug("Rotation: ability + basic attacks")
        else:
            logger.debug("Rotation: basic attacks only (all abilities on cooldown)")

    # ── Death Detection and Respawn ──────────────────────────────

    def is_dead(self) -> bool:
        """Detect if the player is dead (death screen or respawn prompt visible).

        Checks for death-related UI elements using template matching and
        falls back to checking if the player's HP bar has disappeared.

        Returns:
            True if the player appears to be dead.
        """
        screenshot = self._screen.capture_full()

        # Check for death screen / respawn button templates
        for template_name in ("death_screen", "respawn_button", "respawn_prompt"):
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Death detected via template '%s'", template_name)
                return True

        # Fallback: check player HP — update from screenshot
        self._player_state.update()
        if self._player_state.max_hp > 0 and self._player_state.hp <= 0:
            logger.info("Death detected: HP is 0")
            return True

        return False

    def handle_respawn(self) -> bool:
        """Handle the death screen by clicking respawn and waiting for reload.

        Returns:
            True if respawn was handled successfully, False if timed out.
        """
        logger.info("Handling respawn...")

        start = time.monotonic()
        while time.monotonic() - start < RESPAWN_WAIT_TIMEOUT:
            screenshot = self._screen.capture_full()

            # Look for respawn/OK button to click
            for template_name in ("respawn_button", "respawn_prompt", "ok_button"):
                try:
                    match = self._matcher.find(template_name, screenshot, threshold=0.6)
                except FileNotFoundError:
                    continue
                if match is not None:
                    logger.info("Clicking respawn button '%s' at (%d, %d)",
                                template_name, match.x, match.y)
                    self._input.click(match.x, match.y)
                    time.sleep(2.0)  # Wait for respawn animation
                    break
            else:
                # No respawn button found — may have already respawned
                # Check if we're alive again
                self._player_state.update()
                if self._player_state.hp > 0:
                    logger.info("Player is alive again after respawn")
                    return True
                time.sleep(DEATH_SCREEN_CHECK_INTERVAL)
                continue

            # After clicking respawn, wait briefly and check if alive
            time.sleep(1.0)
            self._player_state.update()
            if self._player_state.hp > 0:
                logger.info("Respawn successful, HP=%d/%d",
                            self._player_state.hp, self._player_state.max_hp)
                return True

        logger.warning("Respawn handling timed out after %.0fs", RESPAWN_WAIT_TIMEOUT)
        return False

    def navigate_back_to_mob_area(self, mob_location: Optional[tuple[int, int]] = None) -> None:
        """After respawn, walk back toward the quest mob area.

        Uses a simple approach: walk forward for a duration since the
        respawn point is usually near the island's spawn location. Callers
        should use Navigator.teleport_to_island() for cross-island travel.

        Args:
            mob_location: Optional screen coordinate hint for mob area direction.
        """
        logger.info("Navigating back to mob area after respawn")
        # Walk forward for a few seconds to leave spawn point
        self._input.key_hold("w", 3.0)
        time.sleep(0.5)

    # ── HP Monitoring and Healing ────────────────────────────────

    def is_low_hp(self) -> bool:
        """Check if the player's HP is below the configured low HP threshold.

        Returns:
            True if HP is below the threshold percentage of max HP.
        """
        self._player_state.update()
        max_hp = self._player_state.max_hp
        if max_hp <= 0:
            return False
        hp_ratio = self._player_state.hp / max_hp
        if hp_ratio < self._low_hp_threshold:
            logger.warning("Low HP detected: %d/%d (%.0f%% < %.0f%% threshold)",
                           self._player_state.hp, max_hp,
                           hp_ratio * 100, self._low_hp_threshold * 100)
            return True
        return False

    def heal(self) -> None:
        """Attempt to heal by eating food from inventory or retreating.

        Tries to open inventory and use a food item. If no food is available,
        retreats from combat briefly to allow natural HP regen.
        """
        logger.info("Attempting to heal")

        # Try using food from inventory (common Blox Fruits healing approach)
        # Food items appear in the hotbar or can be used from inventory
        # Press number keys 1-3 for hotbar food slots
        for key in ["1", "2", "3"]:
            self._input.key_press(key)
            time.sleep(0.3)

        # If food didn't work, retreat from combat briefly for natural regen
        self._retreat_from_combat()

    def _retreat_from_combat(self) -> None:
        """Move away from enemies briefly to avoid taking damage.

        Walks backward and jumps to create distance.
        """
        logger.info("Retreating from combat for HP recovery")
        # Jump back
        self._input.key_press("space")
        self._input.key_hold("s", REPOSITION_DISTANCE_DURATION)
        time.sleep(0.5)

        # Wait briefly for some HP regen
        time.sleep(2.0)

    # ── Aggro Management ─────────────────────────────────────────

    def check_aggro(self) -> bool:
        """Check if too many enemies are attacking the player.

        Returns:
            True if the number of nearby enemies exceeds the safe threshold.
        """
        enemies = self.find_all_enemies()
        count = len(enemies)
        if count > MAX_NEARBY_ENEMIES:
            logger.warning("Too many enemies nearby: %d (max %d)", count, MAX_NEARBY_ENEMIES)
            return True
        return False

    def reposition(self) -> None:
        """Reposition to pull fewer mobs when overwhelmed.

        Walks away from the cluster of enemies to break aggro on some
        of them, then returns to engage fewer targets.
        """
        logger.info("Repositioning to reduce aggro")

        # Move away from the center of enemy mass
        self._input.key_press("space")  # Jump
        time.sleep(0.1)
        self._input.key_hold("s", REPOSITION_DISTANCE_DURATION)  # Walk backward
        time.sleep(0.3)

        # Slight side-step to avoid running into more mobs
        self._input.key_hold("a", 0.5)
        time.sleep(0.3)

        # Walk back forward a bit to re-engage fewer enemies
        self._input.key_hold("w", 0.8)
        time.sleep(0.2)

    # ── Enemy Status ─────────────────────────────────────────────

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

    # ── Enhanced Combat Loop ─────────────────────────────────────

    def combat_loop(
        self,
        required_kills: int,
        progress_callback: Optional[object] = None,
        stop_check: Optional[object] = None,
    ) -> int:
        """Continuously find, target, and attack enemies until kill count is met.

        This enhanced loop integrates ability rotation, death handling,
        low HP healing, and aggro management.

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
        last_hp_check = time.monotonic()
        no_enemy_count = 0
        max_no_enemy_retries = 10
        hp_check_interval = 3.0  # Check HP every 3 seconds

        logger.info("Starting combat loop: %d kills required", required_kills)

        while kills < required_kills:
            # Check for external stop signal
            if stop_check is not None and callable(stop_check) and stop_check():
                logger.info("Combat loop stopped by external signal after %d kills", kills)
                break

            # Check for death
            if self.is_dead():
                logger.warning("Player died during combat at %d/%d kills", kills, required_kills)
                if self.handle_respawn():
                    self.navigate_back_to_mob_area()
                    logger.info("Resuming combat after respawn")
                else:
                    logger.error("Failed to respawn, aborting combat loop")
                    break
                continue

            # Periodic HP check
            now = time.monotonic()
            if now - last_hp_check >= hp_check_interval:
                last_hp_check = now
                if self.is_low_hp():
                    self.heal()
                    # Re-check if still low after healing
                    if self.is_low_hp():
                        logger.warning("Still low HP after healing, continuing cautiously")

                # Check aggro
                if self.check_aggro():
                    self.reposition()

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
                # Use combat rotation (abilities + basic attacks) instead of basic only
                self.combat_rotation()

                if self.is_enemy_dead(enemy):
                    kills += 1
                    logger.info("Enemy killed! (%d/%d)", kills, required_kills)
                    time.sleep(POST_KILL_DELAY)

                    if progress_callback is not None and callable(progress_callback):
                        progress_callback(kills, required_kills)
                    break

                # Check for death mid-combat
                if self.is_dead():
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

    # ── Internal Helpers ─────────────────────────────────────────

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
