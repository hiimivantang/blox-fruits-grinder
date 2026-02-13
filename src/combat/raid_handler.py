"""Raid participation: detects raid portals and fights through enemy waves for bonus XP."""

import logging
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.combat.combat_system import CombatSystem
from src.core.player_state import PlayerState
from src.vision.ocr_reader import OCRReader
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# Minimum player level to consider joining raids (too low and you can't contribute)
MIN_RAID_LEVEL = 300

# How long to wait for each wave to complete before considering it timed out
WAVE_TIMEOUT = 120.0

# How long to wait for the entire raid before aborting
RAID_TIMEOUT = 600.0

# How long to search for enemies in a wave before declaring it cleared
WAVE_CLEAR_NO_ENEMY_THRESHOLD = 8.0

# Region at 1920x1080 where raid invitation / portal prompts appear (center screen)
RAID_PROMPT_REGION = {"x": 660, "y": 350, "w": 600, "h": 200}

# Region at 1920x1080 where wave status text appears (top center)
WAVE_STATUS_REGION = {"x": 660, "y": 20, "w": 600, "h": 60}

# Keywords indicating a raid invitation or portal is available
RAID_INVITATION_KEYWORDS = ["raid", "enter", "join", "portal", "challenge"]

# Keywords indicating a wave has been completed
WAVE_COMPLETE_KEYWORDS = ["wave complete", "wave cleared", "next wave", "wave defeated"]

# Keywords indicating the raid has ended
RAID_END_KEYWORDS = ["raid complete", "raid cleared", "victory", "congratulations", "rewards"]


class RaidHandler:
    """Detects raid portals and fights through enemy waves for bonus XP.

    Monitors the screen for raid invitations/portals, evaluates if the player
    is high enough level to participate, enters the raid, fights through
    enemy waves using the combat system, and exits when done.
    """

    def __init__(
        self,
        combat_system: Optional[CombatSystem] = None,
        player_state: Optional[PlayerState] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        input_controller: Optional[InputController] = None,
        ocr_reader: Optional[OCRReader] = None,
    ) -> None:
        """Initialize the raid handler.

        Args:
            combat_system: CombatSystem for fighting raid enemies.
            player_state: PlayerState for reading level.
            screen_capture: ScreenCapture for taking screenshots.
            template_matcher: TemplateMatcher for detecting raid UI elements.
            input_controller: InputController for sending inputs.
            ocr_reader: OCRReader for reading raid text.
        """
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player_state = player_state or PlayerState(self._screen)
        self._combat = combat_system or CombatSystem(
            input_controller=self._input,
            screen_capture=self._screen,
            template_matcher=self._matcher,
            player_state=self._player_state,
        )
        self._ocr = ocr_reader or OCRReader(self._screen)

        self._base_resolution = (1920, 1080)
        self._in_raid = False
        self._waves_completed = 0

    @property
    def in_raid(self) -> bool:
        """Whether the player is currently inside a raid."""
        return self._in_raid

    @property
    def waves_completed(self) -> int:
        """Number of waves completed in the current raid."""
        return self._waves_completed

    # ── Raid Detection ───────────────────────────────────────────

    def detect_raid_prompt(self) -> bool:
        """Check the screen for a raid invitation or portal prompt.

        Looks for raid-related templates and OCR text in the prompt region.

        Returns:
            True if a raid prompt/portal was detected on screen.
        """
        screenshot = self._screen.capture_full()

        # Check for raid-specific templates
        for template_name in ("raid_portal", "raid_invitation", "raid_prompt"):
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Raid template '%s' detected at (%d, %d)",
                            template_name, match.x, match.y)
                return True

        # OCR check on the prompt region
        region = self._scale_region(RAID_PROMPT_REGION)
        prompt_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        text = self._ocr.read_text_from_image(prompt_area).lower()
        if any(keyword in text for keyword in RAID_INVITATION_KEYWORDS):
            logger.info("Raid prompt detected via OCR: %r", text)
            return True

        return False

    def is_worth_joining(self, player_level: int) -> bool:
        """Evaluate if the player should join a raid based on level.

        Players below MIN_RAID_LEVEL are too weak to contribute meaningfully.

        Args:
            player_level: Player's current level.

        Returns:
            True if the player is high enough level to join.
        """
        if player_level < MIN_RAID_LEVEL:
            logger.debug("Player level %d < %d — too low for raids",
                         player_level, MIN_RAID_LEVEL)
            return False
        logger.info("Player level %d is sufficient for raid participation", player_level)
        return True

    # ── Raid Entry ───────────────────────────────────────────────

    def enter_raid(self) -> bool:
        """Enter a raid by interacting with the portal/prompt.

        Clicks the enter/join button on the raid prompt, then waits for
        the raid to start (loading screen / wave 1 beginning).

        Returns:
            True if the raid was entered successfully.
        """
        logger.info("Attempting to enter raid")
        screenshot = self._screen.capture_full()

        # Try clicking raid-specific templates (join/enter buttons)
        for template_name in ("raid_enter_button", "raid_join_button", "raid_portal"):
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Clicking raid entry '%s' at (%d, %d)",
                            template_name, match.x, match.y)
                self._input.click(match.x, match.y)
                time.sleep(2.0)
                self._in_raid = True
                self._waves_completed = 0
                return True

        # Fallback: press E to interact with a nearby portal
        self._input.key_press("e")
        time.sleep(1.0)

        # Check if we entered (look for wave status or raid UI)
        if self._detect_wave_status() is not None:
            logger.info("Raid entered via interaction")
            self._in_raid = True
            self._waves_completed = 0
            return True

        # Try clicking center of the prompt region as last resort
        region = self._scale_region(RAID_PROMPT_REGION)
        center_x = region["x"] + region["w"] // 2
        center_y = region["y"] + region["h"] // 2
        self._input.click(center_x, center_y)
        time.sleep(2.0)

        if self._detect_wave_status() is not None:
            logger.info("Raid entered via prompt click")
            self._in_raid = True
            self._waves_completed = 0
            return True

        logger.warning("Failed to enter raid")
        return False

    # ── Raid Combat ──────────────────────────────────────────────

    def run_raid(self) -> bool:
        """Fight through all raid waves until the raid ends.

        Fights enemies each wave, detects wave completion, and detects
        the overall raid end screen.

        Returns:
            True if the raid was completed successfully, False if aborted.
        """
        if not self._in_raid:
            logger.warning("run_raid called but not in a raid")
            return False

        logger.info("Starting raid combat")
        raid_start = time.monotonic()

        while time.monotonic() - raid_start < RAID_TIMEOUT:
            # Check for raid end
            if self._detect_raid_end():
                logger.info("Raid completed! Waves cleared: %d", self._waves_completed)
                self._in_raid = False
                return True

            # Fight the current wave
            wave_cleared = self._fight_wave()
            if wave_cleared:
                self._waves_completed += 1
                logger.info("Wave %d cleared", self._waves_completed)

            # Check for death during raid
            if self._combat.is_dead():
                logger.warning("Died during raid at wave %d", self._waves_completed + 1)
                if self._combat.handle_respawn():
                    logger.info("Respawned during raid — continuing")
                else:
                    logger.error("Failed to respawn during raid — aborting")
                    self._in_raid = False
                    return False

        logger.warning("Raid timed out after %.0fs", RAID_TIMEOUT)
        self._in_raid = False
        return False

    def _fight_wave(self) -> bool:
        """Fight all enemies in the current raid wave.

        Finds and attacks enemies until no enemies remain for a sustained
        period (wave cleared) or the wave times out.

        Returns:
            True if the wave was cleared (no enemies remaining).
        """
        wave_start = time.monotonic()
        last_enemy_seen = time.monotonic()

        while time.monotonic() - wave_start < WAVE_TIMEOUT:
            # Check for wave completion notification
            wave_status = self._detect_wave_status()
            if wave_status is not None:
                lower_status = wave_status.lower()
                if any(kw in lower_status for kw in WAVE_COMPLETE_KEYWORDS):
                    return True
                if any(kw in lower_status for kw in RAID_END_KEYWORDS):
                    return True

            # Check for death
            if self._combat.is_dead():
                return False

            # Check HP and heal if needed
            if self._combat.is_low_hp():
                self._combat.heal()

            # Check aggro
            if self._combat.check_aggro():
                self._combat.reposition()

            # Find and attack enemies
            enemy = self._combat.find_enemy()
            if enemy is None:
                elapsed_no_enemy = time.monotonic() - last_enemy_seen
                if elapsed_no_enemy >= WAVE_CLEAR_NO_ENEMY_THRESHOLD:
                    logger.info("No enemies for %.1fs — wave likely cleared",
                                elapsed_no_enemy)
                    return True
                # Search for enemies
                self._combat._search_for_enemies()
                time.sleep(0.5)
                continue

            last_enemy_seen = time.monotonic()
            self._combat.target_enemy(enemy)
            self._combat.combat_rotation()

        logger.warning("Wave timed out after %.0fs", WAVE_TIMEOUT)
        return False

    # ── Raid End Detection ───────────────────────────────────────

    def _detect_raid_end(self) -> bool:
        """Detect if the raid has ended (completion screen or exit prompt).

        Returns:
            True if a raid end screen was detected.
        """
        screenshot = self._screen.capture_full()

        # Check for raid end templates
        for template_name in ("raid_complete", "raid_victory", "raid_rewards"):
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Raid end detected via template '%s'", template_name)
                return True

        # OCR check on wave status region
        wave_status = self._detect_wave_status()
        if wave_status is not None:
            lower = wave_status.lower()
            if any(kw in lower for kw in RAID_END_KEYWORDS):
                logger.info("Raid end detected via OCR: %r", wave_status)
                return True

        return False

    def _detect_wave_status(self) -> Optional[str]:
        """Read the wave status text from the top-center UI region.

        Returns:
            The wave status text, or None if no text was detected.
        """
        screenshot = self._screen.capture_full()
        region = self._scale_region(WAVE_STATUS_REGION)
        status_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        text = self._ocr.read_text_from_image(status_area).strip()
        if text:
            return text
        return None

    # ── Raid Exit ────────────────────────────────────────────────

    def exit_raid(self) -> bool:
        """Leave the raid and return to the normal game world.

        Clicks through reward screens and any exit prompts.

        Returns:
            True if the raid was exited successfully.
        """
        logger.info("Exiting raid")

        # Click through any reward / completion screens
        for _ in range(5):
            screenshot = self._screen.capture_full()

            for template_name in ("ok_button", "close_button", "continue_button",
                                  "raid_exit_button", "leave_button"):
                try:
                    match = self._matcher.find(template_name, screenshot, threshold=0.6)
                except FileNotFoundError:
                    continue
                if match is not None:
                    logger.info("Clicking '%s' to exit raid at (%d, %d)",
                                template_name, match.x, match.y)
                    self._input.click(match.x, match.y)
                    time.sleep(1.0)
                    break
            else:
                # No buttons found — try pressing Escape
                self._input.key_press("escape")
                time.sleep(0.5)

        # Wait for game world to load
        time.sleep(3.0)

        self._in_raid = False
        logger.info("Raid exited")
        return True

    # ── Internal Helpers ─────────────────────────────────────────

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
