"""Input automation module using pyautogui for mouse and keyboard control."""

import random
import time
from typing import Sequence

import pyautogui


# Disable pyautogui's built-in pause and failsafe for bot use
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True  # Keep failsafe: move mouse to corner to abort


class InputController:
    """Sends mouse and keyboard inputs to the Roblox client.

    All inputs include configurable small random delays (50-150ms)
    to appear more human-like and avoid detection.
    """

    def __init__(
        self,
        min_delay_ms: int = 50,
        max_delay_ms: int = 150,
    ) -> None:
        """Initialize input controller.

        Args:
            min_delay_ms: Minimum random delay between actions in milliseconds.
            max_delay_ms: Maximum random delay between actions in milliseconds.
        """
        self._min_delay = min_delay_ms / 1000.0
        self._max_delay = max_delay_ms / 1000.0

    def _human_delay(self) -> None:
        """Sleep for a small random duration to mimic human input timing."""
        delay = random.uniform(self._min_delay, self._max_delay)
        time.sleep(delay)

    # ── Mouse Methods ──────────────────────────────────────────────

    def click(self, x: int, y: int, button: str = "left") -> None:
        """Click at the given screen position.

        Args:
            x: X coordinate on screen.
            y: Y coordinate on screen.
            button: Mouse button to click ("left", "right", or "middle").
        """
        self._human_delay()
        pyautogui.click(x, y, button=button)

    def move_to(self, x: int, y: int) -> None:
        """Move the mouse cursor to a screen position.

        Args:
            x: Target X coordinate.
            y: Target Y coordinate.
        """
        self._human_delay()
        pyautogui.moveTo(x, y)

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.3) -> None:
        """Click-drag from one position to another.

        Args:
            x1: Start X coordinate.
            y1: Start Y coordinate.
            x2: End X coordinate.
            y2: End Y coordinate.
            duration: Time in seconds for the drag motion.
        """
        self._human_delay()
        pyautogui.moveTo(x1, y1)
        pyautogui.mouseDown()
        pyautogui.moveTo(x2, y2, duration=duration)
        pyautogui.mouseUp()

    # ── Keyboard Methods ───────────────────────────────────────────

    def key_press(self, key: str) -> None:
        """Press and release a single key.

        Args:
            key: Key name (e.g. "w", "enter", "space", "escape").
        """
        self._human_delay()
        pyautogui.press(key)

    def key_hold(self, key: str, duration: float = 0.5) -> None:
        """Hold a key down for a duration, then release.

        Args:
            key: Key name to hold.
            duration: How long to hold the key in seconds.
        """
        self._human_delay()
        pyautogui.keyDown(key)
        time.sleep(duration)
        pyautogui.keyUp(key)

    def key_combo(self, keys: Sequence[str]) -> None:
        """Press a combination of keys simultaneously (e.g. Ctrl+C).

        Args:
            keys: Sequence of key names to press together.
        """
        self._human_delay()
        pyautogui.hotkey(*keys)

    def type_text(self, text: str, interval: float = 0.05) -> None:
        """Type a string of text character by character.

        Args:
            text: The text to type.
            interval: Delay in seconds between each character.
        """
        self._human_delay()
        pyautogui.typewrite(text, interval=interval)
