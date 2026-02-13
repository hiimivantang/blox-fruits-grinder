"""Core grinding loop: orchestrates quest selection, navigation, combat, and turn-in."""

import logging
import time
from typing import Optional

from src.automation.input_controller import InputController
from src.combat.boss_farmer import BossFarmer
from src.combat.combat_system import CombatSystem
from src.combat.raid_handler import RaidHandler
from src.core.player_state import PlayerState
from src.core.reconnect import Reconnector
from src.core.stat_allocator import StatAllocator
from src.core.state_machine import BotState, BotStateMachine, StateHandler
from src.navigation.navigator import Navigator
from src.navigation.sea_transition import SeaTransition
from src.quests.quest_db import Quest, QuestDB
from src.quests.quest_manager import QuestManager
from src.quests.route_planner import (
    DynamicRouteOptimizer,
    RouteChangeReason,
    RoutePlanner,
)
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)

# How long to wait when mob area is empty before re-checking
MOB_AREA_EMPTY_WAIT = 3.0

# Maximum retries for quest NPC not found before giving up on this quest
MAX_NPC_RETRY = 3

# Delay between full grinding iterations (prevents tight-loop CPU burn)
LOOP_TICK_DELAY = 0.1


class _IdleHandler(StateHandler):
    """IDLE state: selects the best quest and transitions to travel or quest accept.

    Also evaluates dynamic route adjustments: checks for overcrowding, low
    XP/hour, boss spawns, and raid opportunities before committing to a quest.
    """

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        logger.info("Entering IDLE state — selecting next quest")

    def update(self) -> Optional[BotState]:
        g = self._grinder

        # Check for disconnect
        if g.reconnector.is_disconnected():
            return BotState.DISCONNECTED

        # Refresh player state
        g.player_state.update()

        # Record XP snapshot for the dynamic optimizer
        g.route_optimizer.record_xp_snapshot(
            g.player_state.level, g.player_state.xp_percent,
        )

        # Check if a sea transition is needed
        if g.sea_transition.should_transition(g.player_state.level, g.player_state.sea):
            logger.info(
                "Sea transition needed: level %d in %s Sea",
                g.player_state.level, g.player_state.sea,
            )
            return BotState.SEA_TRANSITION

        # ── Check for boss spawns ───────────────────────────────────
        boss = g.boss_farmer.check_for_boss()
        if boss is not None:
            current_quest_xp = (
                g.quest_manager.active_quest.xp_reward
                if g.quest_manager.active_quest else 0
            )
            if g.boss_farmer.is_worth_farming(
                boss,
                g.player_state.level,
                g.player_state.sea,
                g.player_state.island,
                current_quest_xp,
            ) and g.route_optimizer.should_switch_to_boss(boss.xp_reward):
                logger.info(
                    "Route change: switching to boss %s (reason: %s)",
                    boss.name, RouteChangeReason.BOSS_AVAILABLE.name,
                )
                g.boss_farmer.farm_boss(boss)
                return None  # Re-enter IDLE after boss

        # ── Check for raid opportunities ────────────────────────────
        if g.raid_handler.detect_raid_prompt():
            if g.raid_handler.is_worth_joining(g.player_state.level):
                if g.route_optimizer.should_switch_to_raid():
                    logger.info(
                        "Route change: joining raid (reason: %s)",
                        RouteChangeReason.RAID_AVAILABLE.name,
                    )
                    if g.raid_handler.enter_raid():
                        g.raid_handler.run_raid()
                        g.raid_handler.exit_raid()
                    return None  # Re-enter IDLE after raid

        # Check if we already have an active quest
        if g.quest_manager.active_quest is not None:
            # Already have a quest — go fight
            logger.info("Active quest found: %s — moving to combat", g.quest_manager.active_quest.name)
            return BotState.COMBAT

        # ── Dynamic route evaluation ────────────────────────────────
        # If the optimizer flags a problem, skip the problematic quest
        change_reason = g.route_optimizer.evaluate()
        if change_reason is not None and g._selected_quest is not None:
            logger.info(
                "Route change: skipping quest %s (reason: %s)",
                g._selected_quest.id, change_reason.name,
            )
            g.route_optimizer.mark_quest_skipped(g._selected_quest.id)
            g._selected_quest = None

        # Select best quest (skip any that the optimizer flagged)
        quest = self._select_quest_with_fallback(g)
        if quest is None:
            logger.warning("No suitable quest found for level %d — staying idle", g.player_state.level)
            time.sleep(2.0)
            return None

        g._selected_quest = quest
        logger.info("Selected quest: %s on %s", quest.name, quest.island)

        # Notify the optimizer about the new quest
        g.route_optimizer.on_quest_start(
            quest.id, quest.kill_count, quest.xp_reward,
        )

        # Do we need to travel to a different island?
        if quest.island.lower() != g.player_state.island.lower():
            return BotState.TRAVELING
        return BotState.QUEST_ACCEPT

    def _select_quest_with_fallback(self, g: "Grinder") -> Optional[Quest]:
        """Select a quest, skipping any the optimizer has flagged.

        First tries the normal ``select_best_quest`` path.  If that quest
        has been skipped, iterates through alternatives from ``QuestDB``.
        """
        # Primary selection
        quest = g.quest_manager.select_best_quest(
            g.player_state.level,
            g.player_state.sea,
            g.player_state.island,
        )
        if quest is not None and not g.route_optimizer.is_quest_skipped(quest.id):
            return quest

        # Fallback: iterate available quests and pick the first non-skipped one
        available = g.quest_manager._quest_db.get_available_quests(
            g.player_state.level, g.player_state.sea,
        )
        for candidate in reversed(available):  # highest level first
            if candidate.is_boss:
                continue
            if g.route_optimizer.is_quest_skipped(candidate.id):
                continue
            logger.info(
                "Route change: falling back to alternative quest %s on %s",
                candidate.name, candidate.island,
            )
            return candidate

        return None

    def exit(self) -> None:
        pass


class _TravelHandler(StateHandler):
    """TRAVELING state: teleports to the quest island."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        quest = self._grinder._selected_quest
        if quest is not None:
            logger.info("Traveling to island: %s", quest.island)

    def update(self) -> Optional[BotState]:
        g = self._grinder
        quest = g._selected_quest
        if quest is None:
            return BotState.IDLE

        success = g.navigator.teleport_to_island(quest.island)
        if success:
            logger.info("Arrived at %s", quest.island)
            return BotState.QUEST_ACCEPT

        logger.warning("Teleport to %s failed — retrying", quest.island)
        time.sleep(1.0)
        return None

    def exit(self) -> None:
        pass


class _QuestAcceptHandler(StateHandler):
    """QUEST_ACCEPT state: walk to quest NPC and accept the quest."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder
        self._retries = 0

    def enter(self) -> None:
        self._retries = 0

    def update(self) -> Optional[BotState]:
        g = self._grinder
        quest = g._selected_quest
        if quest is None:
            return BotState.IDLE

        accepted = g.quest_manager.accept_quest(quest)
        if accepted:
            logger.info("Quest accepted: %s", quest.name)
            return BotState.COMBAT

        self._retries += 1
        if self._retries >= MAX_NPC_RETRY:
            logger.warning("Failed to accept quest %s after %d retries — re-selecting", quest.name, MAX_NPC_RETRY)
            g._selected_quest = None
            return BotState.IDLE

        logger.info("Retrying quest accept (%d/%d)", self._retries, MAX_NPC_RETRY)
        time.sleep(1.0)
        return None

    def exit(self) -> None:
        pass


class _CombatHandler(StateHandler):
    """COMBAT state: fight mobs until quest kill count is met.

    Notifies the DynamicRouteOptimizer on each kill and periodically checks
    whether the area is overcrowded, returning to IDLE to re-select if so.
    """

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder
        self._no_enemy_wait_count = 0

    def enter(self) -> None:
        self._no_enemy_wait_count = 0
        logger.info("Entering COMBAT state")

    def update(self) -> Optional[BotState]:
        g = self._grinder

        # Check for disconnect
        if not g.reconnector.is_roblox_running():
            return BotState.DISCONNECTED

        # Check for death
        if g.combat_system.is_dead():
            return BotState.DEAD

        # Check quest progress
        current, required = g.quest_manager.read_quest_progress()
        if g.quest_manager.is_quest_complete:
            logger.info("Quest kill count met (%d/%d) — turning in", current, required)
            return BotState.QUEST_TURNIN

        # ── Dynamic route check: overcrowded / low XP rate ──────────
        change_reason = g.route_optimizer.evaluate()
        if change_reason is not None:
            active = g.quest_manager.active_quest
            if active is not None:
                logger.info(
                    "Route change mid-combat: abandoning quest %s (reason: %s)",
                    active.name, change_reason.name,
                )
                g.route_optimizer.mark_quest_skipped(active.id)
            # Return to IDLE so quest selection can pick an alternative
            return BotState.IDLE

        # Run one combat rotation cycle
        enemy = g.combat_system.find_enemy()
        if enemy is None:
            self._no_enemy_wait_count += 1
            if self._no_enemy_wait_count > 10:
                # Walk around to find enemies
                g.combat_system._search_for_enemies()
                self._no_enemy_wait_count = 0
            else:
                time.sleep(MOB_AREA_EMPTY_WAIT)
            return None

        self._no_enemy_wait_count = 0
        g.combat_system.target_enemy(enemy)
        g.combat_system.combat_rotation()

        if g.combat_system.is_enemy_dead(enemy):
            logger.info("Enemy killed")
            g._total_kills += 1
            g.route_optimizer.on_kill()

        return None

    def exit(self) -> None:
        pass


class _QuestTurnInHandler(StateHandler):
    """QUEST_TURNIN state: walk back to quest NPC and turn in."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder
        self._retries = 0

    def enter(self) -> None:
        self._retries = 0
        logger.info("Turning in quest")

    def update(self) -> Optional[BotState]:
        g = self._grinder

        turned_in = g.quest_manager.turn_in_quest()
        if turned_in:
            g._quests_completed += 1
            g._log_iteration_stats()
            logger.info("Quest turned in — total quests completed: %d", g._quests_completed)
            # Notify optimizer so skip-list is cleared for next cycle
            g.route_optimizer.on_quest_complete()
            g.route_optimizer.record_xp_snapshot(
                g.player_state.level, g.player_state.xp_percent,
            )
            # Check for stat allocation opportunity
            if g.player_state.unspent_points > 0:
                return BotState.STAT_ALLOCATE
            return BotState.IDLE

        self._retries += 1
        if self._retries >= MAX_NPC_RETRY:
            logger.warning("Turn-in failed after %d retries — re-selecting quest", MAX_NPC_RETRY)
            g._selected_quest = None
            return BotState.IDLE

        logger.info("Retrying turn-in (%d/%d)", self._retries, MAX_NPC_RETRY)
        time.sleep(1.0)
        return None

    def exit(self) -> None:
        pass


class _DeadHandler(StateHandler):
    """DEAD state: handle respawn, then resume combat."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        logger.warning("Player died — handling respawn")

    def update(self) -> Optional[BotState]:
        g = self._grinder

        if g.combat_system.handle_respawn():
            g.combat_system.navigate_back_to_mob_area()
            logger.info("Respawned — resuming")
            # If we have an active quest, go back to combat
            if g.quest_manager.active_quest is not None:
                return BotState.COMBAT
            return BotState.IDLE

        # Retry respawn next tick
        time.sleep(1.0)
        return None

    def exit(self) -> None:
        pass


class _StatAllocateHandler(StateHandler):
    """STAT_ALLOCATE state: allocate unspent stat points using configured ratios."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        logger.info("Entering STAT_ALLOCATE state")

    def update(self) -> Optional[BotState]:
        g = self._grinder
        g.stat_allocator.allocate()
        return BotState.IDLE

    def exit(self) -> None:
        pass


class _SeaTransitionHandler(StateHandler):
    """SEA_TRANSITION state: transition between seas when level threshold is reached."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        logger.info("Entering SEA_TRANSITION state")

    def update(self) -> Optional[BotState]:
        g = self._grinder
        current_sea = g.player_state.sea
        success = g.sea_transition.transition(current_sea)
        if success:
            # Refresh player state to pick up new sea/location
            g.player_state.update()
            logger.info("Sea transition complete — now in %s Sea", g.player_state.sea)
        else:
            logger.warning("Sea transition failed — returning to IDLE to retry")
        return BotState.IDLE

    def exit(self) -> None:
        pass


class _DisconnectedHandler(StateHandler):
    """DISCONNECTED state: detect and recover from disconnects."""

    def __init__(self, grinder: "Grinder") -> None:
        self._grinder = grinder

    def enter(self) -> None:
        logger.warning("Entering DISCONNECTED state — attempting reconnect")

    def update(self) -> Optional[BotState]:
        g = self._grinder
        if g.reconnector.reconnect():
            logger.info("Reconnected — refreshing player state and resuming")
            g.player_state.update()
            return BotState.IDLE
        # Retry next tick
        time.sleep(5.0)
        return None

    def exit(self) -> None:
        pass


class Grinder:
    """Orchestrates the full grinding loop: pick quest, travel, fight, turn in, repeat.

    Integrates PlayerState, QuestManager, Navigator, CombatSystem,
    BotStateMachine, DynamicRouteOptimizer, BossFarmer, and RaidHandler
    to automate the leveling journey with adaptive route adjustments.
    """

    def __init__(
        self,
        screen_capture: Optional[ScreenCapture] = None,
        input_controller: Optional[InputController] = None,
        template_matcher: Optional[TemplateMatcher] = None,
        player_state: Optional[PlayerState] = None,
        navigator: Optional[Navigator] = None,
        quest_manager: Optional[QuestManager] = None,
        combat_system: Optional[CombatSystem] = None,
        quest_db: Optional[QuestDB] = None,
        route_planner: Optional[RoutePlanner] = None,
        stat_allocator: Optional[StatAllocator] = None,
        sea_transition: Optional[SeaTransition] = None,
        reconnector: Optional[Reconnector] = None,
        route_optimizer: Optional[DynamicRouteOptimizer] = None,
        boss_farmer: Optional[BossFarmer] = None,
        raid_handler: Optional[RaidHandler] = None,
    ) -> None:
        """Initialize the grinder with all required subsystems.

        Subsystems are created automatically if not provided, allowing
        easy testing by injecting mocks.
        """
        # Shared infrastructure
        self._screen = screen_capture or ScreenCapture()
        self._input = input_controller or InputController()
        self._matcher = template_matcher or TemplateMatcher(self._screen)

        # Core modules
        self.player_state = player_state or PlayerState(
            self._screen, input_controller=self._input,
        )
        self.navigator = navigator or Navigator(
            self._input, self._screen, self._matcher,
        )
        _quest_db = quest_db or QuestDB()
        _route_planner = route_planner or RoutePlanner()
        self.quest_manager = quest_manager or QuestManager(
            navigator=self.navigator,
            screen_capture=self._screen,
            template_matcher=self._matcher,
            input_controller=self._input,
            quest_db=_quest_db,
            route_planner=_route_planner,
        )
        self.combat_system = combat_system or CombatSystem(
            input_controller=self._input,
            screen_capture=self._screen,
            template_matcher=self._matcher,
            player_state=self.player_state,
        )
        self.stat_allocator = stat_allocator or StatAllocator(
            player_state=self.player_state,
            input_controller=self._input,
            screen_capture=self._screen,
        )
        self.sea_transition = sea_transition or SeaTransition(
            player_state=self.player_state,
            navigator=self.navigator,
            input_controller=self._input,
            screen_capture=self._screen,
            template_matcher=self._matcher,
        )
        self.reconnector = reconnector or Reconnector(
            screen_capture=self._screen,
            input_controller=self._input,
            template_matcher=self._matcher,
            player_state=self.player_state,
        )

        # Dynamic route optimization
        self.route_optimizer = route_optimizer or DynamicRouteOptimizer()
        self.boss_farmer = boss_farmer or BossFarmer(
            combat_system=self.combat_system,
            navigator=self.navigator,
            player_state=self.player_state,
            screen_capture=self._screen,
            template_matcher=self._matcher,
            input_controller=self._input,
        )
        self.raid_handler = raid_handler or RaidHandler(
            combat_system=self.combat_system,
            player_state=self.player_state,
            screen_capture=self._screen,
            template_matcher=self._matcher,
            input_controller=self._input,
        )

        # State machine
        self._state_machine = BotStateMachine()
        self._register_handlers()

        # Session tracking
        self._selected_quest: Optional[Quest] = None
        self._running = False
        self._quests_completed = 0
        self._total_kills = 0
        self._session_start: float = 0.0
        self._xp_at_start: float = 0.0
        self._level_at_start: int = 0

    @property
    def state_machine(self) -> BotStateMachine:
        """The underlying state machine."""
        return self._state_machine

    @property
    def is_running(self) -> bool:
        """Whether the grinder loop is currently active."""
        return self._running

    @property
    def quests_completed(self) -> int:
        """Number of quests completed this session."""
        return self._quests_completed

    @property
    def total_kills(self) -> int:
        """Total enemies killed this session."""
        return self._total_kills

    @property
    def session_duration(self) -> float:
        """Seconds elapsed since the grinder started."""
        if self._session_start == 0.0:
            return 0.0
        return time.monotonic() - self._session_start

    def start(self) -> None:
        """Start the grinding loop.

        Initializes player state, starts the state machine in IDLE,
        and enters the main tick loop. Blocks until stop() is called.
        """
        logger.info("Grinder starting")
        self._running = True
        self._session_start = time.monotonic()
        self._quests_completed = 0
        self._total_kills = 0

        # Get initial player state
        self.player_state.update()
        self._level_at_start = self.player_state.level
        self._xp_at_start = self.player_state.xp_percent

        logger.info(
            "Session started: level=%d sea=%s island=%s",
            self.player_state.level,
            self.player_state.sea,
            self.player_state.island,
        )

        self._state_machine.start(BotState.IDLE)

        # Main loop
        while self._running:
            self._state_machine.tick()
            time.sleep(LOOP_TICK_DELAY)

        logger.info("Grinder stopped")

    def stop(self) -> None:
        """Signal the grinding loop to stop after the current tick."""
        logger.info("Grinder stop requested")
        self._running = False

    def tick_once(self) -> None:
        """Run a single tick of the state machine.

        Useful for external drivers (e.g., GUI thread) that manage
        their own loop timing. Callers must call start_session() first.
        """
        if not self._state_machine._started:
            self._state_machine.start(BotState.IDLE)
            self._session_start = time.monotonic()
            self.player_state.update()
            self._level_at_start = self.player_state.level
            self._xp_at_start = self.player_state.xp_percent
        self._state_machine.tick()

    def _register_handlers(self) -> None:
        """Register all state handlers with the state machine."""
        self._state_machine.register_handler(BotState.IDLE, _IdleHandler(self))
        self._state_machine.register_handler(BotState.TRAVELING, _TravelHandler(self))
        self._state_machine.register_handler(BotState.QUEST_ACCEPT, _QuestAcceptHandler(self))
        self._state_machine.register_handler(BotState.COMBAT, _CombatHandler(self))
        self._state_machine.register_handler(BotState.QUEST_TURNIN, _QuestTurnInHandler(self))
        self._state_machine.register_handler(BotState.STAT_ALLOCATE, _StatAllocateHandler(self))
        self._state_machine.register_handler(BotState.DEAD, _DeadHandler(self))
        self._state_machine.register_handler(BotState.DISCONNECTED, _DisconnectedHandler(self))
        self._state_machine.register_handler(BotState.SEA_TRANSITION, _SeaTransitionHandler(self))

    def _log_iteration_stats(self) -> None:
        """Log XP gained, quests completed, and kills for this loop iteration."""
        self.player_state.update()
        elapsed = self.session_duration
        elapsed_min = elapsed / 60.0 if elapsed > 0 else 0

        levels_gained = self.player_state.level - self._level_at_start
        logger.info(
            "Session stats: quests=%d kills=%d levels_gained=%d "
            "current_level=%d elapsed=%.1fm",
            self._quests_completed,
            self._total_kills,
            levels_gained,
            self.player_state.level,
            elapsed_min,
        )
