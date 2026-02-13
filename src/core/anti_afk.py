"""Anti-AFK and popup handling to prevent kicks and dismiss interruptions."""

import logging
import random
import threading
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# How often to send anti-AFK inputs (seconds)
ANTI_AFK_INTERVAL = 60.0

# How often to scan for popups (seconds)
POPUP_SCAN_INTERVAL = 5.0

# Template names for common popups (looked up in assets/templates/)
POPUP_TEMPLATES: list[str] = [
    "popup_premium",
    "popup_gamepass",
    "popup_gift",
    "popup_chat_message",
    "popup_close_button",
    "popup_x_button",
]


class AntiAFK:
    """Prevents AFK kicks and handles unexpected popups.

    Runs on a background thread so it doesn't interrupt the main bot loop.
    Sends periodic anti-AFK inputs (camera wiggle, small jump) and scans
    for common popups to dismiss them.
    """

    def __init__(
        self,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
    ) -> None:
        """Initialize anti-AFK handler.

        Args:
            input_controller: InputController for sending inputs.
            screen_capture: ScreenCapture for taking screenshots.
            template_matcher: TemplateMatcher for detecting popups.
        """
        self._input = input_controller or InputController()
        self._screen = screen_capture or ScreenCapture()
        self._matcher = template_matcher or TemplateMatcher(self._screen)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_afk_action: float = 0.0
        self._last_popup_scan: float = 0.0
        self._afk_actions_count = 0
        self._popups_dismissed_count = 0

    @property
    def is_running(self) -> bool:
        """Whether the anti-AFK background thread is active."""
        return self._running

    @property
    def afk_actions_count(self) -> int:
        """Total anti-AFK actions performed this session."""
        return self._afk_actions_count

    @property
    def popups_dismissed_count(self) -> int:
        """Total popups dismissed this session."""
        return self._popups_dismissed_count

    def start(self) -> None:
        """Start the anti-AFK background thread."""
        if self._running:
            logger.warning("AntiAFK already running")
            return

        self._running = True
        self._last_afk_action = time.monotonic()
        self._last_popup_scan = time.monotonic()
        self._afk_actions_count = 0
        self._popups_dismissed_count = 0

        self._thread = threading.Thread(
            target=self._background_loop,
            name="AntiAFK",
            daemon=True,
        )
        self._thread.start()
        logger.info("AntiAFK background thread started")

    def stop(self) -> None:
        """Stop the anti-AFK background thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info(
            "AntiAFK stopped — AFK actions: %d, popups dismissed: %d",
            self._afk_actions_count,
            self._popups_dismissed_count,
        )

    def _background_loop(self) -> None:
        """Main background loop: anti-AFK inputs + popup scanning."""
        while self._running:
            try:
                now = time.monotonic()

                # Anti-AFK inputs
                if now - self._last_afk_action >= ANTI_AFK_INTERVAL:
                    self._send_afk_input()
                    self._last_afk_action = now

                # Popup detection and dismissal
                if now - self._last_popup_scan >= POPUP_SCAN_INTERVAL:
                    self._scan_and_dismiss_popups()
                    self._last_popup_scan = now

                # Sleep briefly to avoid busy-looping
                time.sleep(1.0)

            except Exception:
                logger.exception("Error in AntiAFK background loop")
                time.sleep(2.0)

    def _send_afk_input(self) -> None:
        """Send a subtle anti-AFK input to prevent being kicked.

        Randomly picks between camera wiggle and a small jump to
        vary the input pattern.
        """
        action = random.choice(["camera_wiggle", "jump"])

        if action == "camera_wiggle":
            # Small camera rotation via mouse drag
            center_x, center_y = 960, 540
            offset = random.randint(10, 30)
            direction = random.choice([-1, 1])
            self._input.drag(
                center_x, center_y,
                center_x + offset * direction, center_y,
                duration=0.15,
            )
            logger.debug("AntiAFK: camera wiggle (offset=%d)", offset * direction)
        else:
            # Small jump
            self._input.key_press("space")
            logger.debug("AntiAFK: jump")

        self._afk_actions_count += 1

    def _scan_and_dismiss_popups(self) -> None:
        """Scan the screen for known popups and dismiss them."""
        try:
            screenshot = self._screen.capture_full()
        except Exception:
            logger.debug("AntiAFK: failed to capture screen for popup scan")
            return

        # Try each popup template
        for template_name in POPUP_TEMPLATES:
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.75)
            except FileNotFoundError:
                # Template not available — skip silently
                continue

            if match is not None:
                logger.info(
                    "AntiAFK: detected popup '%s' at (%d, %d) conf=%.2f — dismissing",
                    template_name, match.x, match.y, match.confidence,
                )
                self._dismiss_popup(template_name, match.x, match.y)
                self._popups_dismissed_count += 1
                # Re-capture after dismissal to check for stacked popups
                time.sleep(0.5)
                try:
                    screenshot = self._screen.capture_full()
                except Exception:
                    return

    def _dismiss_popup(self, template_name: str, x: int, y: int) -> None:
        """Dismiss a detected popup.

        For close/X button templates, clicks the matched position.
        For other popup types, tries Escape first then clicks the
        detected area.

        Args:
            template_name: The template that matched.
            x: X coordinate of the match center.
            y: Y coordinate of the match center.
        """
        if "close" in template_name or "x_button" in template_name:
            # Click directly on the close/X button
            self._input.click(x, y)
            logger.debug("AntiAFK: clicked close button at (%d, %d)", x, y)
        else:
            # Try Escape key first (works for most Roblox popups)
            self._input.key_press("escape")
            time.sleep(0.3)

            # Verify popup is gone by re-checking
            try:
                screenshot = self._screen.capture_full()
                still_there = self._matcher.find(template_name, screenshot, threshold=0.75)
            except (FileNotFoundError, Exception):
                still_there = None

            if still_there is not None:
                # Escape didn't work — try clicking the popup (sometimes dismisses)
                self._input.click(x, y)
                logger.debug(
                    "AntiAFK: Escape failed for '%s', clicked at (%d, %d)",
                    template_name, x, y,
                )
