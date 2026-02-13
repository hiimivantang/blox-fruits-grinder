"""Disconnect detection and auto-reconnect for uninterrupted grinding."""

import logging
import subprocess
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.core.player_state import PlayerState
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# Template names for disconnect/crash detection
DISCONNECT_TEMPLATES: list[str] = [
    "disconnect_screen",
    "connection_lost",
    "error_code",
    "kicked_screen",
]

# Template names for reconnect/rejoin buttons
RECONNECT_TEMPLATES: list[str] = [
    "reconnect_button",
    "rejoin_button",
    "retry_button",
]

# OCR keywords that indicate a disconnect screen
DISCONNECT_KEYWORDS: list[str] = [
    "disconnected",
    "connection lost",
    "kicked",
    "error code",
    "lost connection",
    "timed out",
]

# Roblox application bundle ID on macOS
ROBLOX_APP_NAME = "RobloxPlayer"

# How long to wait for Roblox to fully launch and load (seconds)
ROBLOX_LAUNCH_WAIT = 30.0

# How long to wait after clicking reconnect/rejoin (seconds)
RECONNECT_WAIT = 15.0

# Max attempts before giving up on reconnect via button
MAX_RECONNECT_ATTEMPTS = 3

# Region to OCR for disconnect text (center of screen at 1920x1080)
DISCONNECT_OCR_REGION: dict[str, int] = {
    "x": 560,
    "y": 340,
    "w": 800,
    "h": 400,
}


class Reconnector:
    """Detects disconnects and automatically rejoins the game.

    Handles three disconnect scenarios:
    1. Disconnect screen with Reconnect/Rejoin button — clicks the button
    2. Roblox client crash (window disappeared) — relaunches and rejoins
    3. Error code screen — clicks retry or relaunches

    After reconnect, triggers PlayerState.update() to re-detect game state.
    """

    def __init__(
        self,
        screen_capture: Optional[ScreenCapture] = None,
        input_controller: Optional[InputController] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        player_state: Optional[PlayerState] = None,
    ) -> None:
        """Initialize reconnector.

        Args:
            screen_capture: ScreenCapture for taking screenshots.
            input_controller: InputController for clicking buttons.
            template_matcher: TemplateMatcher for detecting UI elements.
            player_state: PlayerState for verifying reconnect success.
        """
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._player_state = player_state or PlayerState(self._screen)

        self._reconnect_count = 0
        self._last_disconnect_time: float = 0.0

    @property
    def reconnect_count(self) -> int:
        """Total reconnects performed this session."""
        return self._reconnect_count

    @property
    def last_disconnect_time(self) -> float:
        """Monotonic timestamp of the last disconnect detection."""
        return self._last_disconnect_time

    def is_disconnected(self) -> bool:
        """Check if the player is currently disconnected.

        Uses template matching for disconnect screens, then OCR fallback
        for text-based detection.

        Returns:
            True if a disconnect screen is detected.
        """
        try:
            screenshot = self._screen.capture_full()
        except Exception:
            # Screen capture failure likely means window is gone
            logger.warning("Screen capture failed — possible Roblox crash")
            return True

        # Check for disconnect screen templates
        for template_name in DISCONNECT_TEMPLATES:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.75)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info(
                    "Disconnect detected via template '%s' at (%d, %d) conf=%.2f",
                    template_name, match.x, match.y, match.confidence,
                )
                return True

        # OCR fallback: read center-screen text for disconnect keywords
        try:
            from src.vision.ocr_reader import OCRReader
            ocr = OCRReader()
            region = DISCONNECT_OCR_REGION
            region_img = self._screen.capture_region(
                region["x"], region["y"], region["w"], region["h"],
            )
            text = ocr.read_text_from_image(region_img).lower()
            for keyword in DISCONNECT_KEYWORDS:
                if keyword in text:
                    logger.info("Disconnect detected via OCR: '%s' found in text", keyword)
                    return True
        except Exception:
            logger.debug("OCR disconnect check failed — ignoring")

        return False

    def is_roblox_running(self) -> bool:
        """Check if the Roblox client process is running.

        Returns:
            True if a Roblox process is found.
        """
        try:
            result = subprocess.run(
                ["pgrep", "-f", ROBLOX_APP_NAME],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.returncode == 0
        except Exception:
            logger.debug("Failed to check Roblox process — assuming running")
            return True

    def reconnect(self) -> bool:
        """Attempt to reconnect to the game.

        Tries the following strategies in order:
        1. Click Reconnect/Rejoin button if visible on the disconnect screen
        2. If Roblox crashed, relaunch and rejoin Blox Fruits
        3. Verify reconnection by checking PlayerState

        Returns:
            True if successfully reconnected, False otherwise.
        """
        self._last_disconnect_time = time.monotonic()
        logger.info("Starting reconnect attempt #%d", self._reconnect_count + 1)

        # Strategy 1: Click reconnect/rejoin button
        if self._try_click_reconnect():
            if self._verify_reconnected():
                self._reconnect_count += 1
                logger.info("Reconnected via button click")
                return True

        # Strategy 2: Check if Roblox is still running
        if not self.is_roblox_running():
            logger.warning("Roblox process not found — attempting relaunch")
            if self._relaunch_roblox():
                if self._verify_reconnected():
                    self._reconnect_count += 1
                    logger.info("Reconnected after Roblox relaunch")
                    return True

        # Strategy 3: Try pressing Escape and then reconnect button (stacked dialogs)
        self._input.key_press("escape")
        time.sleep(1.0)
        if self._try_click_reconnect():
            if self._verify_reconnected():
                self._reconnect_count += 1
                logger.info("Reconnected after dismissing overlay")
                return True

        logger.warning("Reconnect failed — will retry next tick")
        return False

    def _try_click_reconnect(self) -> bool:
        """Try to find and click a reconnect/rejoin button.

        Returns:
            True if a button was found and clicked.
        """
        for attempt in range(MAX_RECONNECT_ATTEMPTS):
            try:
                screenshot = self._screen.capture_full()
            except Exception:
                logger.debug("Screen capture failed during reconnect attempt %d", attempt + 1)
                time.sleep(2.0)
                continue

            for template_name in RECONNECT_TEMPLATES:
                try:
                    match = self._matcher.find(template_name, screenshot, threshold=0.7)
                except FileNotFoundError:
                    continue
                if match is not None:
                    logger.info(
                        "Found '%s' at (%d, %d) — clicking",
                        template_name, match.x, match.y,
                    )
                    self._input.click(match.x, match.y)
                    time.sleep(RECONNECT_WAIT)
                    return True

            # No button found — try OCR to find clickable text
            try:
                from src.vision.ocr_reader import OCRReader
                ocr = OCRReader()
                text = ocr.read_text_from_image(screenshot).lower()
                if "reconnect" in text or "rejoin" in text or "retry" in text:
                    # Click center of screen as fallback (where buttons usually are)
                    logger.info("Found reconnect text via OCR — clicking center screen")
                    self._input.click(960, 600)
                    time.sleep(RECONNECT_WAIT)
                    return True
            except Exception:
                pass

            time.sleep(2.0)

        return False

    def _relaunch_roblox(self) -> bool:
        """Relaunch the Roblox client on macOS.

        Opens Roblox via the 'open' command and waits for it to load.

        Returns:
            True if Roblox was successfully relaunched.
        """
        try:
            logger.info("Launching Roblox client")
            subprocess.run(
                ["open", "-a", "Roblox"],
                timeout=10,
            )
        except Exception:
            logger.error("Failed to launch Roblox via 'open' command")
            return False

        # Wait for Roblox to start
        logger.info("Waiting %.0fs for Roblox to launch", ROBLOX_LAUNCH_WAIT)
        time.sleep(ROBLOX_LAUNCH_WAIT)

        if not self.is_roblox_running():
            logger.error("Roblox failed to start after relaunch")
            return False

        # Try to rejoin Blox Fruits — look for a play/join button
        logger.info("Roblox launched — attempting to rejoin Blox Fruits")
        return self._rejoin_blox_fruits()

    def _rejoin_blox_fruits(self) -> bool:
        """Navigate through Roblox menus to rejoin Blox Fruits.

        Looks for play/join buttons or the Blox Fruits game entry.

        Returns:
            True if navigation to Blox Fruits was initiated.
        """
        # Wait a moment for the Roblox home screen to appear
        time.sleep(5.0)

        # Try to find a "Rejoin last server" or Blox Fruits in recents
        rejoin_templates = ["rejoin_last_server", "blox_fruits_icon", "play_button"]
        for template_name in rejoin_templates:
            try:
                match = self._matcher.wait_for(template_name, timeout=10.0, threshold=0.7)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Found '%s' — clicking to rejoin", template_name)
                self._input.click(match.x, match.y)
                time.sleep(RECONNECT_WAIT)
                return True

        logger.warning("Could not find Blox Fruits to rejoin after relaunch")
        return False

    def _verify_reconnected(self) -> bool:
        """Verify that we've successfully reconnected to the game.

        Checks that the game HUD is visible by attempting to read player state.

        Returns:
            True if player state can be read (indicating we're in-game).
        """
        # Wait for loading screens to finish
        logger.info("Verifying reconnection — waiting for game to load")
        time.sleep(5.0)

        # Try to read player state — if level > 0, we're in the game
        for attempt in range(5):
            try:
                self._player_state.update()
                if self._player_state.level > 0:
                    logger.info(
                        "Reconnect verified: level=%d sea=%s island=%s",
                        self._player_state.level,
                        self._player_state.sea,
                        self._player_state.island,
                    )
                    return True
            except Exception:
                pass
            time.sleep(3.0)

        logger.warning("Reconnect verification failed — player state unreadable")
        return False
