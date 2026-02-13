"""Stat point allocation: automatically distributes stat points based on configured ratios."""

import json
import logging
import os
import time
from typing import Any, Optional

from src.automation.input_controller import InputController
from src.core.player_state import PlayerState
from src.vision.screen_capture import ScreenCapture

logger = logging.getLogger(__name__)

# Default stat allocation ratios
DEFAULT_RATIOS: dict[str, float] = {
    "defense": 0.40,
    "melee": 0.30,
    "blox_fruit": 0.30,
}

# UI positions of the "+" buttons for each stat at 1920x1080 resolution.
# These are to the right of each stat row in the stats panel.
STAT_PLUS_BUTTONS: dict[str, dict[str, int]] = {
    "melee": {"x": 380, "y": 260},
    "defense": {"x": 380, "y": 300},
    "sword": {"x": 380, "y": 340},
    "gun": {"x": 380, "y": 380},
    "blox_fruit": {"x": 380, "y": 420},
}

# Key to open/close the stats menu
STATS_MENU_KEY = "m"

# Wait time for stats menu animation
STATS_MENU_OPEN_DELAY = 0.8
STATS_MENU_CLOSE_DELAY = 0.3

# Delay between clicks on the + button (to avoid double-click issues)
CLICK_DELAY = 0.12


class StatAllocator:
    """Allocates stat points according to configured ratios.

    Opens the stats menu, reads current stats and unspent points,
    calculates how many points to put in each stat, clicks the + buttons,
    then closes the menu and verifies points were spent.
    """

    def __init__(
        self,
        player_state: Optional[PlayerState] = None,
        input_controller: Optional[InputController] = None,
        screen_capture: Optional[ScreenCapture] = None,
        config_path: Optional[str] = None,
    ) -> None:
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._player_state = player_state or PlayerState(
            self._screen, input_controller=self._input,
        )
        self._ratios = dict(DEFAULT_RATIOS)
        self._base_resolution = (1920, 1080)

        if config_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_path = os.path.join(project_root, "config", "settings.json")
        self._load_ratios(config_path)

    def _load_ratios(self, config_path: str) -> None:
        """Load stat allocation ratios from settings.json."""
        try:
            with open(config_path, "r") as f:
                config: dict[str, Any] = json.load(f)
            ratios_raw = config.get("stat_ratios", {})
            if isinstance(ratios_raw, dict):
                for key in ("defense", "melee", "blox_fruit"):
                    val = ratios_raw.get(key)
                    if isinstance(val, (int, float)) and val >= 0:
                        self._ratios[key] = float(val)
            logger.info("Loaded stat ratios: %s", self._ratios)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("Could not load stat ratios from %s: %s — using defaults", config_path, e)

    @property
    def ratios(self) -> dict[str, float]:
        """Current stat allocation ratios."""
        return dict(self._ratios)

    def set_ratios(self, ratios: dict[str, float]) -> None:
        """Update stat allocation ratios at runtime.

        Args:
            ratios: Dict with keys 'defense', 'melee', 'blox_fruit' and float values.
        """
        for key in ("defense", "melee", "blox_fruit"):
            val = ratios.get(key)
            if isinstance(val, (int, float)) and val >= 0:
                self._ratios[key] = float(val)
        logger.info("Stat ratios updated: %s", self._ratios)

    def has_unspent_points(self) -> bool:
        """Check if the player has unspent stat points (from cached PlayerState)."""
        return self._player_state.unspent_points > 0

    def allocate(self) -> bool:
        """Open stats menu, allocate all unspent points, close menu, and verify.

        Returns:
            True if points were successfully allocated, False otherwise.
        """
        # Open stats menu and read current state
        self._input.key_press(STATS_MENU_KEY)
        time.sleep(STATS_MENU_OPEN_DELAY)

        # Read fresh stat data from the open menu
        screenshot = self._screen.capture_full()
        self._player_state._update_stat_values(screenshot)
        self._player_state._update_unspent_points(screenshot)

        unspent = self._player_state.unspent_points
        if unspent <= 0:
            logger.info("No unspent stat points to allocate")
            self._close_menu()
            return True

        logger.info("Allocating %d stat points (ratios: %s)", unspent, self._ratios)

        # Calculate how many points go to each stat
        allocation = self._calculate_allocation(unspent)
        logger.info("Allocation plan: %s", allocation)

        # Click the + button for each stat the required number of times
        total_clicked = 0
        for stat_name, count in allocation.items():
            if count <= 0:
                continue
            self._click_plus_button(stat_name, count)
            total_clicked += count

        # Close the menu
        self._close_menu()

        # Verify points were spent by re-reading stats
        self._player_state.update_stats()
        remaining = self._player_state.unspent_points
        if remaining < unspent:
            spent = unspent - remaining
            logger.info(
                "Stat allocation complete: spent %d/%d points (%d remaining)",
                spent, unspent, remaining,
            )
            return True

        logger.warning(
            "Stat allocation may have failed: %d points remaining (started with %d)",
            remaining, unspent,
        )
        return False

    def _calculate_allocation(self, points: int) -> dict[str, int]:
        """Calculate how many points to allocate to each stat.

        Distributes points according to the configured ratios using
        largest-remainder method to handle rounding.

        Args:
            points: Number of unspent points to distribute.

        Returns:
            Dict mapping stat name to number of points to allocate.
        """
        total_ratio = sum(self._ratios.values())
        if total_ratio <= 0:
            return {}

        # Calculate raw (fractional) allocation
        raw: dict[str, float] = {}
        for stat, ratio in self._ratios.items():
            raw[stat] = points * (ratio / total_ratio)

        # Floor allocation
        allocation: dict[str, int] = {stat: int(val) for stat, val in raw.items()}
        allocated = sum(allocation.values())
        remainder = points - allocated

        # Distribute remaining points by largest fractional remainder
        if remainder > 0:
            remainders = {
                stat: raw[stat] - allocation[stat]
                for stat in raw
            }
            for stat in sorted(remainders, key=lambda s: remainders[s], reverse=True):
                if remainder <= 0:
                    break
                allocation[stat] += 1
                remainder -= 1

        return allocation

    def _click_plus_button(self, stat_name: str, count: int) -> None:
        """Click the + button for a stat the specified number of times.

        Args:
            stat_name: One of 'melee', 'defense', 'sword', 'gun', 'blox_fruit'.
            count: Number of times to click.
        """
        if stat_name not in STAT_PLUS_BUTTONS:
            logger.warning("Unknown stat name: %s", stat_name)
            return

        pos = self._scale_position(STAT_PLUS_BUTTONS[stat_name])
        logger.debug("Clicking + for %s %d times at (%d, %d)", stat_name, count, pos["x"], pos["y"])

        for _ in range(count):
            self._input.click(pos["x"], pos["y"])
            time.sleep(CLICK_DELAY)

    def _scale_position(self, pos: dict[str, int]) -> dict[str, int]:
        """Scale a UI position from base resolution to actual screen resolution."""
        mon = self._screen.monitor
        sx = mon["width"] / self._base_resolution[0]
        sy = mon["height"] / self._base_resolution[1]
        return {
            "x": int(pos["x"] * sx),
            "y": int(pos["y"] * sy),
        }

    def _close_menu(self) -> None:
        """Close the stats menu."""
        self._input.key_press(STATS_MENU_KEY)
        time.sleep(STATS_MENU_CLOSE_DELAY)
