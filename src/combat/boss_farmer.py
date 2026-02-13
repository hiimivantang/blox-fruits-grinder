"""Boss farming: detects boss spawns and farms them for bonus XP when level-appropriate."""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

from src.automation.input_controller import InputController
from src.combat.combat_system import CombatSystem
from src.core.player_state import PlayerState
from src.navigation.navigator import Navigator
from src.vision.ocr_reader import OCRReader
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# How long to fight a boss before giving up (seconds)
BOSS_FIGHT_TIMEOUT = 120.0

# How often to check for boss spawns during normal grinding (seconds)
BOSS_SPAWN_CHECK_INTERVAL = 30.0

# Maximum travel distance (in islands) to consider a boss "worth it"
# If on same island, always worth it; otherwise boss must provide significant XP.
SAME_ISLAND_XP_MULTIPLIER = 1.0
DIFFERENT_ISLAND_XP_MULTIPLIER = 2.0  # Boss must give 2x quest XP to justify travel

# Boss notification region at 1920x1080 (center-top of screen where spawn msgs appear)
BOSS_NOTIFICATION_REGION = {"x": 600, "y": 30, "w": 720, "h": 60}

# Keywords that indicate a boss spawn notification
BOSS_SPAWN_KEYWORDS = ["has spawned", "boss", "appeared", "has arrived"]


@dataclass
class BossEntry:
    """A boss from the bosses.json configuration."""

    id: str
    name: str
    quest_id: str
    sea: str
    island: str
    level_required: int
    level_max: int
    xp_reward: int
    spawn_time_seconds: int
    notes: str


class BossFarmer:
    """Detects boss spawns and farms them for bonus XP when level-appropriate.

    Loads boss configuration from config/bosses.json, monitors the screen for
    boss spawn notifications, evaluates whether a boss is worth farming based
    on level range and travel distance, and engages using the combat system
    with dodge/reposition behavior.
    """

    def __init__(
        self,
        combat_system: Optional[CombatSystem] = None,
        navigator: Optional[Navigator] = None,
        player_state: Optional[PlayerState] = None,
        screen_capture: Optional[ScreenCapture] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        input_controller: Optional[InputController] = None,
        ocr_reader: Optional[OCRReader] = None,
        config_path: Optional[str] = None,
    ) -> None:
        """Initialize the boss farmer.

        Args:
            combat_system: CombatSystem for fighting bosses.
            navigator: Navigator for traveling to boss locations.
            player_state: PlayerState for reading level/sea/island.
            screen_capture: ScreenCapture for taking screenshots.
            template_matcher: TemplateMatcher for detecting boss UI elements.
            input_controller: InputController for sending inputs.
            ocr_reader: OCRReader for reading boss spawn text.
            config_path: Path to bosses.json. Auto-detected if None.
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
        self._navigator = navigator or Navigator(
            self._input, self._screen, self._matcher,
        )
        self._ocr = ocr_reader or OCRReader(self._screen)

        self._bosses: list[BossEntry] = []
        self._load_config(config_path)

        self._last_spawn_check: float = 0.0
        self._base_resolution = (1920, 1080)

    def _load_config(self, config_path: Optional[str]) -> None:
        """Load boss configuration from bosses.json.

        Args:
            config_path: Path to bosses.json, or None to auto-detect.
        """
        if config_path is None:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            config_path = os.path.join(project_root, "config", "bosses.json")

        try:
            with open(config_path, "r") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("Could not load boss config from %s: %s", config_path, e)
            return

        for entry in data.get("bosses", []):
            boss = BossEntry(
                id=entry["id"],
                name=entry["name"],
                quest_id=entry["quest_id"],
                sea=entry["sea"],
                island=entry["island"],
                level_required=entry["level_required"],
                level_max=entry["level_max"],
                xp_reward=entry["xp_reward"],
                spawn_time_seconds=entry["spawn_time_seconds"],
                notes=entry.get("notes", ""),
            )
            self._bosses.append(boss)

        logger.info("Loaded %d boss entries from %s", len(self._bosses), config_path)

    @property
    def bosses(self) -> list[BossEntry]:
        """All configured bosses."""
        return list(self._bosses)

    # ── Boss Spawn Detection ─────────────────────────────────────

    def detect_boss_spawn(self) -> Optional[BossEntry]:
        """Check the screen for a boss spawn notification.

        Looks for boss spawn text via OCR in the notification region,
        and also checks for boss-specific templates.

        Returns:
            The BossEntry if a matching boss spawn was detected, or None.
        """
        screenshot = self._screen.capture_full()

        # Check for boss spawn notification templates
        for template_name in ("boss_spawn", "boss_notification", "boss_icon"):
            try:
                match = self._matcher.find(template_name, screenshot, threshold=0.6)
            except FileNotFoundError:
                continue
            if match is not None:
                logger.info("Boss spawn template '%s' detected at (%d, %d)",
                            template_name, match.x, match.y)
                # Try to identify which boss from OCR
                return self._identify_boss_from_screen(screenshot)

        # OCR check on the notification region
        region = self._scale_region(BOSS_NOTIFICATION_REGION)
        notif_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]

        text = self._ocr.read_text_from_image(notif_area).lower()
        if any(keyword in text for keyword in BOSS_SPAWN_KEYWORDS):
            logger.info("Boss spawn notification detected via OCR: %r", text)
            return self._match_boss_from_text(text)

        return None

    def check_for_boss(self) -> Optional[BossEntry]:
        """Periodically check for boss spawns (throttled).

        Only performs a detection check if enough time has passed since
        the last check (BOSS_SPAWN_CHECK_INTERVAL seconds).

        Returns:
            The BossEntry if a boss spawn was detected, or None.
        """
        now = time.monotonic()
        if now - self._last_spawn_check < BOSS_SPAWN_CHECK_INTERVAL:
            return None

        self._last_spawn_check = now
        return self.detect_boss_spawn()

    # ── Boss Evaluation ──────────────────────────────────────────

    def is_worth_farming(
        self,
        boss: BossEntry,
        player_level: int,
        player_sea: str,
        current_island: str,
        current_quest_xp: int = 0,
    ) -> bool:
        """Evaluate if a boss is worth farming based on level and location.

        Args:
            boss: The boss to evaluate.
            player_level: Player's current level.
            player_sea: Player's current sea ('First', 'Second', 'Third').
            current_island: Player's current island name.
            current_quest_xp: XP reward of the current grinding quest (for comparison).

        Returns:
            True if the boss is worth farming.
        """
        # Must be within level range
        if player_level < boss.level_required:
            logger.debug("Boss %s requires level %d (player is %d) — skipping",
                         boss.name, boss.level_required, player_level)
            return False

        if player_level > boss.level_max:
            logger.debug("Boss %s max level %d exceeded (player is %d) — skipping",
                         boss.name, boss.level_max, player_level)
            return False

        # Must be in the same sea
        if player_sea != boss.sea:
            logger.debug("Boss %s is in %s Sea (player in %s) — skipping",
                         boss.name, boss.sea, player_sea)
            return False

        # If on the same island, always worth it
        if current_island.lower() == boss.island.lower():
            logger.info("Boss %s is on current island — worth farming", boss.name)
            return True

        # If on a different island, boss must give significantly more XP
        if current_quest_xp > 0:
            xp_ratio = boss.xp_reward / current_quest_xp
            if xp_ratio < DIFFERENT_ISLAND_XP_MULTIPLIER:
                logger.debug(
                    "Boss %s XP ratio %.1fx < %.1fx threshold — not worth travel",
                    boss.name, xp_ratio, DIFFERENT_ISLAND_XP_MULTIPLIER,
                )
                return False

        logger.info("Boss %s is worth farming (different island but high XP)", boss.name)
        return True

    def get_best_boss(
        self,
        player_level: int,
        player_sea: str,
        current_island: str,
        current_quest_xp: int = 0,
    ) -> Optional[BossEntry]:
        """Find the best boss to farm for the player's current state.

        Returns the highest-XP boss that passes the is_worth_farming check.

        Args:
            player_level: Player's current level.
            player_sea: Player's current sea.
            current_island: Player's current island.
            current_quest_xp: XP reward of current quest for comparison.

        Returns:
            The best BossEntry to farm, or None if no suitable boss.
        """
        candidates = [
            boss for boss in self._bosses
            if self.is_worth_farming(boss, player_level, player_sea, current_island, current_quest_xp)
        ]
        if not candidates:
            return None

        best = max(candidates, key=lambda b: b.xp_reward)
        logger.info("Best boss to farm: %s (XP: %d)", best.name, best.xp_reward)
        return best

    # ── Boss Combat ──────────────────────────────────────────────

    def farm_boss(self, boss: BossEntry) -> bool:
        """Navigate to and fight a boss.

        Travels to the boss's island if needed, engages combat using the
        ability rotation with dodge/reposition behavior, and returns when
        the boss is defeated or the fight times out.

        Args:
            boss: The boss to farm.

        Returns:
            True if the boss was defeated, False if despawned or timed out.
        """
        logger.info("Starting boss farm: %s on %s", boss.name, boss.island)

        # Navigate to boss island if needed
        self._player_state.update()
        if self._player_state.island.lower() != boss.island.lower():
            logger.info("Traveling to boss island: %s", boss.island)
            if not self._navigator.teleport_to_island(boss.island):
                logger.warning("Failed to teleport to %s — aborting boss farm", boss.island)
                return False

        # Fight the boss
        defeated = self._engage_boss(boss)

        if defeated:
            logger.info("Boss %s defeated!", boss.name)
        else:
            logger.info("Boss %s fight ended (timeout or despawn)", boss.name)

        return defeated

    def _engage_boss(self, boss: BossEntry) -> bool:
        """Fight the boss using combat rotation with dodge/reposition.

        Uses find_enemy to locate the boss (typically the enemy with the
        largest health bar), attacks with ability rotation, and repositions
        when taking too much damage.

        Args:
            boss: The boss being fought.

        Returns:
            True if the boss was defeated (no enemy found after engagement).
        """
        logger.info("Engaging boss: %s", boss.name)
        start = time.monotonic()
        engaged = False
        consecutive_no_enemy = 0
        max_no_enemy_after_engage = 5

        while time.monotonic() - start < BOSS_FIGHT_TIMEOUT:
            # Check for death
            if self._combat.is_dead():
                logger.warning("Died fighting boss %s — respawning", boss.name)
                if self._combat.handle_respawn():
                    # After respawn, boss may have despawned
                    return False
                return False

            # Check HP — retreat and heal if low
            if self._combat.is_low_hp():
                self._combat.heal()

            # Check aggro — reposition if too many adds
            if self._combat.check_aggro():
                self._combat.reposition()

            # Find enemy — boss should be the one with the widest health bar
            enemy = self._find_boss_enemy()
            if enemy is None:
                consecutive_no_enemy += 1
                if engaged and consecutive_no_enemy >= max_no_enemy_after_engage:
                    # We were fighting but boss disappeared — likely defeated or despawned
                    logger.info("Boss %s no longer visible after engagement — likely defeated", boss.name)
                    return True
                # Search for the boss
                self._combat._search_for_enemies()
                time.sleep(0.5)
                continue

            consecutive_no_enemy = 0
            engaged = True

            # Target and use combat rotation (abilities + basic attacks)
            self._combat.target_enemy(enemy)
            self._combat.combat_rotation()

            # Dodge/reposition periodically to avoid boss attacks
            elapsed = time.monotonic() - start
            if int(elapsed) % 8 == 0 and elapsed > 2.0:
                self._dodge_boss_attack()

        logger.warning("Boss fight timed out after %.0fs", BOSS_FIGHT_TIMEOUT)
        return False

    def _find_boss_enemy(self):  # type: ignore[return]
        """Find the boss enemy on screen.

        Bosses typically have wider health bars than regular mobs.
        Returns the enemy with the widest health bar as the most likely boss.

        Returns:
            The EnemyTarget most likely to be the boss, or None.
        """
        enemies = self._combat.find_all_enemies()
        if not enemies:
            return None

        # Boss health bars are wider than regular mobs — pick the widest
        return max(enemies, key=lambda e: e.width)

    def _dodge_boss_attack(self) -> None:
        """Execute a dodge maneuver to avoid boss attacks.

        Jumps sideways briefly then returns to attacking position.
        """
        logger.debug("Dodging boss attack")
        self._input.key_press("space")  # Jump
        time.sleep(0.1)
        self._input.key_hold("a", 0.4)  # Strafe left
        time.sleep(0.2)
        self._input.key_hold("d", 0.4)  # Strafe back right
        time.sleep(0.1)

    # ── Internal Helpers ─────────────────────────────────────────

    def _identify_boss_from_screen(self, screenshot) -> Optional[BossEntry]:
        """Try to identify which boss spawned from screen text.

        Args:
            screenshot: Current screen capture.

        Returns:
            Matching BossEntry, or None.
        """
        region = self._scale_region(BOSS_NOTIFICATION_REGION)
        notif_area = screenshot[
            region["y"]:region["y"] + region["h"],
            region["x"]:region["x"] + region["w"],
        ]
        text = self._ocr.read_text_from_image(notif_area).lower()
        return self._match_boss_from_text(text)

    def _match_boss_from_text(self, text: str) -> Optional[BossEntry]:
        """Match a boss name from OCR text.

        Args:
            text: Lowercase text to search for boss names.

        Returns:
            The matching BossEntry, or None.
        """
        if not text:
            return None

        for boss in self._bosses:
            if boss.name.lower() in text:
                logger.info("Identified boss from text: %s", boss.name)
                return boss

        # No exact match — return None (could be a boss we don't track)
        logger.debug("Could not match boss name from text: %r", text)
        return None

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
