"""Quest management: accept quests from NPCs, track progress, and turn in completed quests."""

import logging
import re
import time
from typing import Optional

import numpy as np

from src.automation.input_controller import InputController
from src.navigation.navigator import Navigator
from src.quests.quest_db import Quest, QuestDB
from src.quests.route_planner import RoutePlanner
from src.vision.ocr_reader import OCRReader
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# UI regions at 1920x1080 base resolution for quest-related HUD elements
QUEST_TRACKER_REGION = {"x": 1550, "y": 200, "w": 350, "h": 60}
QUEST_REWARD_REGION = {"x": 700, "y": 400, "w": 520, "h": 80}

# Timing constants (seconds)
QUEST_ACCEPT_TIMEOUT = 15.0
QUEST_DIALOGUE_DELAY = 0.5
QUEST_CONFIRM_WAIT = 2.0
QUEST_TURNIN_TIMEOUT = 15.0
QUEST_COMPLETION_WAIT = 3.0


class QuestManager:
    """Manages quest lifecycle: accepting quests, reading progress, and turning in completed quests.

    Interacts with quest NPCs through the Navigator module and reads quest
    tracker UI via OCR and template matching.
    """

    # Quests with level_required more than this many levels below the player
    # are skipped due to diminishing XP returns.
    LEVEL_UNDERCUT_THRESHOLD = 30

    # XP ratio: if a local-island quest gives at least this fraction of the
    # optimal quest's XP, prefer it to avoid travel time.
    LOCAL_XP_RATIO = 0.70

    def __init__(
        self,
        navigator: Optional[Navigator] = None,
        screen_capture: Optional[ScreenCapture] = None,
        ocr_reader: Optional[OCRReader] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        input_controller: Optional[InputController] = None,
        quest_db: Optional[QuestDB] = None,
        route_planner: Optional[RoutePlanner] = None,
        base_resolution: tuple[int, int] = (1920, 1080),
    ) -> None:
        """Initialize quest manager.

        Args:
            navigator: Navigator instance for moving to NPCs.
            screen_capture: ScreenCapture instance for screenshots.
            ocr_reader: OCRReader instance for reading quest text.
            template_matcher: TemplateMatcher instance for detecting UI elements.
            input_controller: InputController instance for sending inputs.
            quest_db: QuestDB instance for querying quest data.
            route_planner: RoutePlanner instance for leveling routes.
            base_resolution: The resolution UI regions were defined at.
        """
        self._screen = screen_capture or ScreenCapture()
        self._ocr = ocr_reader or OCRReader(self._screen)
        self._matcher = template_matcher or TemplateMatcher(self._screen)
        self._input = input_controller or InputController()
        self._navigator = navigator or Navigator(
            self._input, self._screen, self._matcher
        )
        self._quest_db = quest_db or QuestDB()
        self._route_planner = route_planner or RoutePlanner()
        self._base_resolution = base_resolution

        # Current quest state
        self._active_quest: Optional[Quest] = None
        self._current_kills: int = 0
        self._required_kills: int = 0

    @property
    def active_quest(self) -> Optional[Quest]:
        """The currently accepted quest, or None."""
        return self._active_quest

    @property
    def current_kills(self) -> int:
        """Number of kills completed for the active quest."""
        return self._current_kills

    @property
    def required_kills(self) -> int:
        """Total kills required for the active quest."""
        return self._required_kills

    @property
    def is_quest_complete(self) -> bool:
        """Whether the active quest's kill requirement has been met."""
        if self._active_quest is None:
            return False
        return self._current_kills >= self._required_kills > 0

    def select_best_quest(
        self, level: int, sea: str, current_island: str
    ) -> Optional[Quest]:
        """Pick the best quest for the player's level, maximising XP/hour.

        Selection strategy (in order):
        1. Use RoutePlanner to get the pre-planned quest for this level.
        2. If no route entry exists, fall back to QuestDB.get_best_quest().
        3. If the selected quest is on a different island, check whether
           a quest on the *current* island provides at least LOCAL_XP_RATIO
           of the XP reward — if so, prefer the local quest to save travel time.
        4. Skip any quest whose level_required is more than
           LEVEL_UNDERCUT_THRESHOLD levels below the player (diminishing returns).

        Args:
            level: Player's current level.
            sea: Current sea ('First', 'Second', or 'Third').
            current_island: The island the player is currently on.

        Returns:
            The best Quest to grind, or None if nothing suitable is available.
        """
        best: Optional[Quest] = None

        # --- Step 1: try the pre-planned leveling route ---
        route = self._route_planner.get_current_route(level)
        if route is not None:
            quest = self._quest_db.get_quest_by_id(route.quest_id)
            if quest is not None:
                best = quest
                logger.debug(
                    "Route planner suggests: %s on %s", quest.name, quest.island,
                )

        # --- Step 2: fallback to QuestDB if no route match ---
        if best is None:
            best = self._quest_db.get_best_quest(level, sea)
            if best is not None:
                logger.debug(
                    "QuestDB fallback suggests: %s on %s", best.name, best.island,
                )

        if best is None:
            logger.warning("No quest available for level %d in %s Sea", level, sea)
            return None

        # --- Step 3: skip quests too far below current level ---
        if level - best.level_required > self.LEVEL_UNDERCUT_THRESHOLD:
            logger.info(
                "Best quest %s (lvl %d) is %d levels below player (%d) — skipping",
                best.name, best.level_required,
                level - best.level_required, level,
            )
            return None

        # --- Step 4: prefer a local quest to avoid travel time ---
        if best.island != current_island:
            local_quests = [
                q for q in self._quest_db.get_quests_for_island(current_island)
                if q.level_required <= level
                and not q.is_boss
                and level - q.level_required <= self.LEVEL_UNDERCUT_THRESHOLD
            ]
            if local_quests:
                # Pick the local quest with the highest XP reward
                best_local = max(local_quests, key=lambda q: q.xp_reward)
                if best_local.xp_reward >= best.xp_reward * self.LOCAL_XP_RATIO:
                    logger.info(
                        "Preferring local quest %s (%d XP) over %s (%d XP) to avoid travel",
                        best_local.name, best_local.xp_reward,
                        best.name, best.xp_reward,
                    )
                    return best_local

        logger.info("Selected quest: %s on %s (%d XP)", best.name, best.island, best.xp_reward)
        return best

    def accept_quest(self, quest: Quest) -> bool:
        """Navigate to the quest NPC, interact, and accept the quest through dialogue.

        Args:
            quest: Quest to accept from the database.

        Returns:
            True if the quest was accepted (quest tracker detected on screen),
            False if acceptance failed.
        """
        logger.info("Accepting quest: %s (NPC: %s)", quest.name, quest.npc_name)

        # Navigate to quest NPC location
        # Use screen center as default NPC target — the Navigator's walk_to_npc
        # will refine via NPC marker template matching
        mon = self._screen.monitor
        npc_target = (mon["width"] // 2, mon["height"] // 2)

        # Walk toward the NPC area
        if not self._navigator.walk_to_npc(npc_target, timeout=QUEST_ACCEPT_TIMEOUT):
            logger.warning("Could not reach quest NPC: %s", quest.npc_name)
            return False

        # Interact with the NPC
        if not self._navigator.interact():
            # Retry interact once — sometimes the first press doesn't register
            time.sleep(0.3)
            if not self._navigator.interact():
                logger.warning("Could not interact with NPC: %s", quest.npc_name)
                return False

        time.sleep(QUEST_DIALOGUE_DELAY)

        # Handle quest dialogue and accept
        self._navigator.handle_dialogue(max_clicks=10)
        time.sleep(QUEST_CONFIRM_WAIT)

        # Verify quest was accepted by checking for quest tracker on screen
        if self._detect_quest_tracker():
            self._active_quest = quest
            self._required_kills = quest.kill_count
            self._current_kills = 0
            logger.info(
                "Quest accepted: %s (kill %d %s)",
                quest.name, quest.kill_count, quest.mob_target,
            )
            # Read initial progress (may already have kills from a previous attempt)
            self._read_quest_progress()
            return True

        logger.warning("Quest tracker not detected after accepting %s", quest.name)
        return False

    def read_quest_progress(self) -> tuple[int, int]:
        """Read quest progress (current kills / required kills) from the quest tracker UI.

        Returns:
            Tuple of (current_kills, required_kills). Returns (0, 0) if
            no quest tracker is visible or progress cannot be read.
        """
        self._read_quest_progress()
        return self._current_kills, self._required_kills

    def turn_in_quest(self) -> bool:
        """Navigate back to the quest NPC and complete the turn-in dialogue.

        Returns:
            True if quest was turned in successfully (completion detected),
            False if turn-in failed.
        """
        if self._active_quest is None:
            logger.warning("No active quest to turn in")
            return False

        quest = self._active_quest
        logger.info("Turning in quest: %s (NPC: %s)", quest.name, quest.npc_name)

        # Navigate to quest NPC for turn-in
        mon = self._screen.monitor
        npc_target = (mon["width"] // 2, mon["height"] // 2)

        if not self._navigator.walk_to_npc(npc_target, timeout=QUEST_TURNIN_TIMEOUT):
            logger.warning("Could not reach quest NPC for turn-in: %s", quest.npc_name)
            return False

        # Interact with NPC
        if not self._navigator.interact():
            time.sleep(0.3)
            if not self._navigator.interact():
                logger.warning("Could not interact with NPC for turn-in: %s", quest.npc_name)
                return False

        time.sleep(QUEST_DIALOGUE_DELAY)

        # Handle turn-in dialogue
        self._navigator.handle_dialogue(max_clicks=10)
        time.sleep(QUEST_COMPLETION_WAIT)

        # Verify quest completion: quest tracker disappears or reward notification shows
        if self._detect_quest_completion():
            logger.info("Quest turned in successfully: %s", quest.name)
            self._active_quest = None
            self._current_kills = 0
            self._required_kills = 0
            return True

        logger.warning("Quest completion not confirmed for: %s", quest.name)
        return False

    # --- Internal detection methods ---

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

    def _crop_region(
        self, screenshot: np.ndarray, region: dict[str, int]
    ) -> np.ndarray:
        """Crop a region from a full screenshot.

        Args:
            screenshot: Full screen BGR image.
            region: Region dict with x, y, w, h at base resolution.

        Returns:
            Cropped BGR image.
        """
        r = self._scale_region(region)
        return screenshot[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]]

    def _detect_quest_tracker(self) -> bool:
        """Check if the quest tracker UI is visible on screen.

        The quest tracker appears in the top-right area when a quest is active,
        showing the quest objective and progress.

        Returns:
            True if quest tracker is detected.
        """
        screenshot = self._screen.capture_full()

        # Try template matching first for a quest tracker icon/panel
        try:
            match = self._matcher.find("quest_tracker", screenshot, threshold=0.6)
            if match is not None:
                logger.debug("Quest tracker template found at (%d, %d)", match.x, match.y)
                return True
        except FileNotFoundError:
            pass

        # Fallback: OCR the quest tracker region for text content
        region_img = self._crop_region(screenshot, QUEST_TRACKER_REGION)
        text = self._ocr.read_text_from_image(region_img)
        if text and len(text.strip()) > 3:
            logger.debug("Quest tracker text detected: %r", text)
            return True

        return False

    def _read_quest_progress(self) -> None:
        """Read current/required kills from the quest tracker UI.

        Updates _current_kills and _required_kills from what's visible
        on the quest tracker.
        """
        screenshot = self._screen.capture_full()
        region_img = self._crop_region(screenshot, QUEST_TRACKER_REGION)
        text = self._ocr.read_text_from_image(region_img)

        if not text:
            logger.debug("No text in quest tracker region")
            return

        parsed = self._parse_quest_progress(text)
        if parsed is not None:
            self._current_kills, self._required_kills = parsed
            logger.debug(
                "Quest progress: %d/%d (raw: %r)",
                self._current_kills, self._required_kills, text,
            )

    @staticmethod
    def _parse_quest_progress(text: str) -> Optional[tuple[int, int]]:
        """Parse quest progress text like '3 / 8' or '3/8' into (current, required).

        Args:
            text: Raw OCR text from the quest tracker region.

        Returns:
            Tuple of (current_kills, required_kills), or None if parsing fails.
        """
        if not text:
            return None

        # Clean common OCR artifacts
        cleaned = text.replace("O", "0").replace("o", "0")
        cleaned = cleaned.replace("l", "1").replace("I", "1")
        cleaned = cleaned.replace(",", "").replace(" ", "")

        # Look for pattern like "3/8" or "3|8"
        match = re.search(r"(\d+)[/|](\d+)", cleaned)
        if match:
            current = int(match.group(1))
            required = int(match.group(2))
            if 0 <= current <= required and required > 0:
                return current, required

        return None

    def _detect_quest_completion(self) -> bool:
        """Detect whether a quest has been completed (turned in).

        Checks two indicators:
        1. Quest tracker disappeared from screen (quest no longer active).
        2. Reward/completion notification visible on screen.

        Returns:
            True if quest completion is detected.
        """
        screenshot = self._screen.capture_full()

        # Check for reward/completion notification
        try:
            reward_match = self._matcher.find(
                "quest_complete", screenshot, threshold=0.6
            )
            if reward_match is not None:
                logger.debug("Quest complete notification found")
                return True
        except FileNotFoundError:
            pass

        # Check for XP reward text in the reward region
        reward_img = self._crop_region(screenshot, QUEST_REWARD_REGION)
        reward_text = self._ocr.read_text_from_image(reward_img).lower()
        if "xp" in reward_text or "reward" in reward_text or "complete" in reward_text:
            logger.debug("Quest reward text detected: %r", reward_text)
            return True

        # Check if quest tracker is gone (quest turned in)
        if not self._detect_quest_tracker():
            logger.debug("Quest tracker no longer visible — quest likely turned in")
            return True

        return False
