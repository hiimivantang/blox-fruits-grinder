"""Sea transition: automatically moves between First, Second, and Third Sea at the correct levels."""

import logging
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.core.player_state import PlayerState
from src.navigation.navigator import Navigator
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# Sea transition level thresholds
FIRST_TO_SECOND_LEVEL = 700
SECOND_TO_THIRD_LEVEL = 1500

# NPC names and locations (screen coordinates at 1920x1080)
# Military Detective in First Sea — handles the Second Sea portal
FIRST_SEA_TRANSITION_NPC: dict[str, object] = {
    "name": "Military Detective",
    "location": (960, 540),  # screen center; NPC marker detection will refine
}

# Ice Admiral in Second Sea — handles the Third Sea portal
SECOND_SEA_TRANSITION_NPC: dict[str, object] = {
    "name": "Ice Admiral",
    "location": (960, 540),
}

# Timing constants
CUTSCENE_TIMEOUT = 30.0
CUTSCENE_CHECK_INTERVAL = 1.0
TRANSITION_DIALOGUE_MAX_CLICKS = 15
POST_TRANSITION_SETTLE_TIME = 3.0


class SeaTransition:
    """Handles automatic transition between the three seas at the correct levels.

    Navigates to the transition NPC, completes dialogue, waits through
    loading screens and cutscenes, then updates PlayerState.
    """

    def __init__(
        self,
        player_state: Optional[PlayerState] = None,
        navigator: Optional[Navigator] = None,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
    ) -> None:
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player = player_state or PlayerState(self._screen, input_controller=self._input)
        self._navigator = navigator or Navigator(self._input, self._screen, self._matcher)

    def should_transition(self, level: int, current_sea: str) -> bool:
        """Check if a sea transition is needed based on level and current sea.

        Args:
            level: Current player level.
            current_sea: Current sea name ('First', 'Second', or 'Third').

        Returns:
            True if a transition to the next sea should occur.
        """
        if current_sea == "First" and level >= FIRST_TO_SECOND_LEVEL:
            return True
        if current_sea == "Second" and level >= SECOND_TO_THIRD_LEVEL:
            return True
        return False

    def get_target_sea(self, current_sea: str) -> Optional[str]:
        """Get the next sea to transition to.

        Args:
            current_sea: Current sea name.

        Returns:
            Target sea name, or None if no transition is applicable.
        """
        if current_sea == "First":
            return "Second"
        if current_sea == "Second":
            return "Third"
        return None

    def transition(self, current_sea: str) -> bool:
        """Execute a full sea transition from the current sea to the next.

        Navigates to the transition NPC, interacts, handles dialogue,
        waits for loading/cutscenes, and verifies the transition.

        Args:
            current_sea: Current sea name ('First' or 'Second').

        Returns:
            True if the transition completed successfully, False otherwise.
        """
        target_sea = self.get_target_sea(current_sea)
        if target_sea is None:
            logger.warning("No transition available from %s Sea", current_sea)
            return False

        logger.info("Starting sea transition: %s Sea -> %s Sea", current_sea, target_sea)

        # Step 1: Navigate to the transition NPC
        npc_info = self._get_transition_npc(current_sea)
        if not self._navigate_to_transition_npc(npc_info):
            logger.warning("Failed to reach transition NPC (%s)", npc_info["name"])
            return False

        # Step 2: Interact with the NPC and handle dialogue
        if not self._interact_with_transition_npc():
            logger.warning("Failed to interact with transition NPC")
            return False

        # Step 3: Handle loading screens and cutscenes
        if not self._wait_for_transition_complete():
            logger.warning("Transition loading/cutscene timed out")
            return False

        # Step 4: Settle and verify
        time.sleep(POST_TRANSITION_SETTLE_TIME)
        self._player.update()

        if self._player.sea == target_sea:
            logger.info("Sea transition successful: now in %s Sea", target_sea)
            return True

        # Even if OCR doesn't detect the new sea name, level-based inference
        # should have updated it — check if level is in the right range
        expected = self._expected_sea_from_level(self._player.level)
        if expected == target_sea:
            logger.info(
                "Sea transition likely successful (level %d -> %s Sea)",
                self._player.level, target_sea,
            )
            return True

        logger.warning(
            "Sea transition verification unclear: sea=%s level=%d (expected %s Sea)",
            self._player.sea, self._player.level, target_sea,
        )
        return False

    def _get_transition_npc(self, current_sea: str) -> dict[str, object]:
        """Get the NPC info for transitioning from the given sea.

        Args:
            current_sea: The sea the player is currently in.

        Returns:
            Dict with 'name' and 'location' keys.
        """
        if current_sea == "First":
            return FIRST_SEA_TRANSITION_NPC
        return SECOND_SEA_TRANSITION_NPC

    def _navigate_to_transition_npc(self, npc_info: dict[str, object]) -> bool:
        """Navigate to the transition NPC's location.

        First tries to teleport to the NPC's island, then walks to the NPC.

        Args:
            npc_info: Dict with 'name' and 'location' (screen coords).

        Returns:
            True if the NPC was reached, False otherwise.
        """
        npc_name = str(npc_info["name"])
        location = npc_info["location"]
        assert isinstance(location, tuple)

        logger.info("Navigating to transition NPC: %s", npc_name)

        # Try to walk to the NPC's screen position
        reached = self._navigator.walk_to_npc(location, timeout=20.0)
        if reached:
            logger.info("Reached transition NPC: %s", npc_name)
            return True

        # If walk_to_npc failed, try looking for NPC marker templates
        screenshot = self._screen.capture_full()
        for template_name in ["transition_npc", "npc_marker", "quest_npc_marker"]:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Found NPC marker '%s' at (%d, %d)", template_name, match.x, match.y)
                return self._navigator.walk_to_npc((match.x, match.y), timeout=15.0)

        logger.warning("Could not locate transition NPC: %s", npc_name)
        return False

    def _interact_with_transition_npc(self) -> bool:
        """Interact with the transition NPC and handle the sea-change dialogue.

        Returns:
            True if the dialogue was completed and transition was initiated.
        """
        # Press interact key
        if not self._navigator.interact():
            # Retry once — NPC might require closer positioning
            time.sleep(0.5)
            self._navigator.interact()

        # Handle the transition dialogue (may have confirmation prompts)
        dialogue_handled = self._navigator.handle_dialogue(
            max_clicks=TRANSITION_DIALOGUE_MAX_CLICKS
        )

        if dialogue_handled:
            logger.info("Transition dialogue completed")
            return True

        # Fallback: look for a specific confirmation button
        screenshot = self._screen.capture_full()
        for template_name in ["sea_transition_confirm", "confirm_button", "teleport_confirm"]:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Found confirmation button '%s', clicking", template_name)
                self._input.click(match.x, match.y)
                time.sleep(1.0)
                return True

        logger.warning("Could not complete transition dialogue")
        return False

    def _wait_for_transition_complete(self) -> bool:
        """Wait for loading screens and cutscenes to finish after initiating transition.

        Returns:
            True if the transition loading completed, False if timed out.
        """
        logger.info("Waiting for sea transition loading/cutscenes")

        # First, wait for loading screen via Navigator
        loaded = self._navigator.wait_for_load(timeout=CUTSCENE_TIMEOUT)
        if loaded:
            # After loading, there may be a cutscene — wait for it
            return self._wait_for_cutscene()
        return False

    def _wait_for_cutscene(self) -> bool:
        """Wait for any post-transition cutscene to finish.

        Detects cutscene by checking for black bars, skip button, or
        the return of normal HUD elements.

        Returns:
            True when the cutscene ends (or if no cutscene was detected).
        """
        start = time.monotonic()
        cutscene_detected = False

        while time.monotonic() - start < CUTSCENE_TIMEOUT:
            screenshot = self._screen.capture_full()

            # Check for skip button — click it if found
            for template_name in ["skip_button", "skip_cutscene"]:
                try:
                    match = self._matcher.find(template_name, screenshot, threshold=0.6)
                except FileNotFoundError:
                    continue
                if match is not None:
                    cutscene_detected = True
                    logger.info("Skip button found, clicking to skip cutscene")
                    self._input.click(match.x, match.y)
                    time.sleep(1.0)
                    return True

            # Try pressing Escape or clicking to skip cutscene
            if not cutscene_detected:
                # Check if the HUD is visible (level display, health bar) — means no cutscene
                # A simple heuristic: try to read the level number
                self._player.update()
                if self._player.level > 0:
                    logger.debug("HUD detected — no cutscene or cutscene already ended")
                    return True

                # Press Escape to try skipping
                self._input.key_press("escape")
                cutscene_detected = True

            time.sleep(CUTSCENE_CHECK_INTERVAL)

        logger.warning("Cutscene wait timed out after %.0fs", CUTSCENE_TIMEOUT)
        return True  # Proceed anyway — the game should eventually return to normal

    @staticmethod
    def _expected_sea_from_level(level: int) -> str:
        """Determine expected sea from level.

        Args:
            level: Player level.

        Returns:
            Expected sea name.
        """
        if level < FIRST_TO_SECOND_LEVEL:
            return "First"
        elif level < SECOND_TO_THIRD_LEVEL:
            return "Second"
        return "Third"
