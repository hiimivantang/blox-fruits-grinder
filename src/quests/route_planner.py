"""Route planner: loads leveling routes and recommends the best quest for a given level.

Includes ``DynamicRouteOptimizer`` which extends the static route plan with
runtime adjustments based on kill rate, XP/hour, and boss/raid opportunities.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RouteEntry:
    """A single leveling route entry."""

    level_min: int
    level_max: int
    sea: str
    island: str
    quest_id: str
    notes: str


class RoutePlanner:
    """Loads leveling routes from config/leveling_routes.json and recommends quests.

    Routes define the optimal quest to grind for each level bracket,
    covering the full 1-2550 range with no gaps. The route file is
    human-editable so users can customize their preferred grinding spots.
    """

    def __init__(self, routes_file: Optional[str] = None) -> None:
        """Initialize the route planner.

        Args:
            routes_file: Path to leveling_routes.json. Defaults to
                         config/leveling_routes.json relative to the project root.
        """
        if routes_file is None:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            routes_file = os.path.join(project_root, "config", "leveling_routes.json")

        self._routes: list[RouteEntry] = []
        self._load(routes_file)

    def _load(self, routes_file: str) -> None:
        """Load routes from a JSON file.

        Args:
            routes_file: Path to the leveling routes JSON file.
        """
        with open(routes_file, "r") as f:
            data = json.load(f)

        for entry in data["routes"]:
            route = RouteEntry(
                level_min=entry["level_min"],
                level_max=entry["level_max"],
                sea=entry["sea"],
                island=entry["island"],
                quest_id=entry["quest_id"],
                notes=entry.get("notes", ""),
            )
            self._routes.append(route)

        # Sort by level_min for consistent ordering
        self._routes.sort(key=lambda r: r.level_min)
        logger.info("Loaded %d leveling routes from %s", len(self._routes), routes_file)

    @property
    def all_routes(self) -> list[RouteEntry]:
        """Return all route entries."""
        return list(self._routes)

    def get_current_route(self, level: int) -> Optional[RouteEntry]:
        """Return the recommended route entry for a given player level.

        Finds the route whose level bracket contains the given level.

        Args:
            level: Player's current level.

        Returns:
            The matching RouteEntry, or None if no route covers this level.
        """
        for route in self._routes:
            if route.level_min <= level <= route.level_max:
                return route
        return None


# ── Dynamic Route Optimizer ─────────────────────────────────────────


class RouteChangeReason(Enum):
    """Reason the optimizer decided to change routes."""

    OVERCROWDED = auto()
    LOW_XP_RATE = auto()
    BOSS_AVAILABLE = auto()
    RAID_AVAILABLE = auto()


@dataclass
class _QuestPerformance:
    """Tracks kill-rate and XP performance for a single quest attempt."""

    quest_id: str
    start_time: float = 0.0
    kills: int = 0
    required_kills: int = 0
    xp_reward: int = 0

    @property
    def elapsed(self) -> float:
        if self.start_time == 0.0:
            return 0.0
        return time.monotonic() - self.start_time

    @property
    def kill_rate(self) -> float:
        """Kills per minute."""
        elapsed_min = self.elapsed / 60.0
        if elapsed_min <= 0:
            return 0.0
        return self.kills / elapsed_min

    @property
    def estimated_xp_per_hour(self) -> float:
        """Estimated XP/hour based on current kill rate and quest XP reward.

        Assumes one quest completion gives ``xp_reward`` and takes
        ``required_kills / kill_rate`` minutes.
        """
        if self.kill_rate <= 0 or self.required_kills <= 0:
            return 0.0
        minutes_per_quest = self.required_kills / self.kill_rate
        if minutes_per_quest <= 0:
            return 0.0
        quests_per_hour = 60.0 / minutes_per_quest
        return quests_per_hour * self.xp_reward


@dataclass
class _XpSnapshot:
    """Point-in-time XP observation for rate calculation."""

    timestamp: float
    level: int
    xp_percent: float


class DynamicRouteOptimizer:
    """Monitors grinding performance and recommends route changes at runtime.

    Tracks kill rate and XP/hour, detects overcrowded areas, and considers
    boss/raid opportunities — all to keep the player on the most efficient
    grinding path.

    The optimizer does **not** own the quest selection logic.  Instead, the
    Grinder (or QuestManager) calls its methods to decide whether to stick
    with the current quest or switch.
    """

    # ── Tuning constants ────────────────────────────────────────────

    # Minimum seconds of combat data before evaluating performance.
    MIN_EVALUATION_TIME: float = 60.0

    # If current kill rate is below this fraction of the expected rate,
    # the area is considered overcrowded.
    OVERCROWDED_KILL_RATE_RATIO: float = 0.50

    # If current XP/hour is below this fraction of the *expected* rate
    # (derived from the quest's XP reward and a baseline kill speed),
    # suggest switching.
    LOW_XP_RATE_RATIO: float = 0.60

    # Baseline expected kills-per-minute used when we have no historical
    # data.  Conservative value — most quest mobs respawn fast enough for
    # 6-10 kills/min at appropriate level.
    BASELINE_KILLS_PER_MINUTE: float = 6.0

    # How many recent XP snapshots to keep for trend analysis.
    MAX_XP_SNAPSHOTS: int = 30

    # Minimum XP/hour a boss must provide *over* the current quest rate
    # for it to be considered worth switching to (as a multiplier).
    BOSS_XP_ADVANTAGE_RATIO: float = 1.5

    def __init__(self) -> None:
        self._current: Optional[_QuestPerformance] = None
        self._xp_snapshots: list[_XpSnapshot] = []
        self._skipped_quest_ids: set[str] = set()
        self._last_route_change_time: float = 0.0

    # ── Quest lifecycle hooks (called by Grinder) ───────────────────

    def on_quest_start(
        self, quest_id: str, required_kills: int, xp_reward: int,
    ) -> None:
        """Call when a new quest is accepted.

        Args:
            quest_id: Quest ID being started.
            required_kills: Total kills required.
            xp_reward: XP reward on completion.
        """
        self._current = _QuestPerformance(
            quest_id=quest_id,
            start_time=time.monotonic(),
            kills=0,
            required_kills=required_kills,
            xp_reward=xp_reward,
        )
        logger.debug(
            "DynamicRouteOptimizer: tracking quest %s (%d kills for %d XP)",
            quest_id, required_kills, xp_reward,
        )

    def on_kill(self) -> None:
        """Call when an enemy is killed during the current quest."""
        if self._current is not None:
            self._current.kills += 1

    def on_quest_complete(self) -> None:
        """Call when the current quest is turned in.

        Resets the overcrowded skip-list so previously skipped quests can
        be reconsidered next iteration.
        """
        self._skipped_quest_ids.clear()
        self._current = None

    def record_xp_snapshot(self, level: int, xp_percent: float) -> None:
        """Record an XP data point for trend analysis.

        Call this periodically (e.g. every quest turn-in or every 30s).

        Args:
            level: Player's current level.
            xp_percent: XP progress toward next level (0-100).
        """
        snap = _XpSnapshot(
            timestamp=time.monotonic(), level=level, xp_percent=xp_percent,
        )
        self._xp_snapshots.append(snap)
        if len(self._xp_snapshots) > self.MAX_XP_SNAPSHOTS:
            self._xp_snapshots = self._xp_snapshots[-self.MAX_XP_SNAPSHOTS:]

    # ── Evaluation queries ──────────────────────────────────────────

    def is_overcrowded(self) -> bool:
        """Return True if the current quest area appears overcrowded.

        Overcrowded means the kill rate is significantly below the expected
        baseline, suggesting other players are competing for mob spawns.
        """
        perf = self._current
        if perf is None or perf.elapsed < self.MIN_EVALUATION_TIME:
            return False

        if perf.kill_rate < self.BASELINE_KILLS_PER_MINUTE * self.OVERCROWDED_KILL_RATE_RATIO:
            logger.info(
                "Area overcrowded: kill rate %.1f/min vs expected %.1f/min "
                "(quest %s)",
                perf.kill_rate, self.BASELINE_KILLS_PER_MINUTE, perf.quest_id,
            )
            return True
        return False

    def is_xp_rate_low(self) -> bool:
        """Return True if current XP/hour is significantly below expectations.

        Uses the quest's XP reward and baseline kill speed to estimate the
        expected rate, then compares against the observed rate from XP
        snapshots.
        """
        perf = self._current
        if perf is None or perf.elapsed < self.MIN_EVALUATION_TIME:
            return False

        expected = self._expected_xp_per_hour(perf)
        if expected <= 0:
            return False

        observed = self._observed_xp_per_hour()
        if observed is None:
            # Not enough snapshot data; fall back to kill-rate estimate
            observed = perf.estimated_xp_per_hour

        if observed <= 0:
            return False

        ratio = observed / expected
        if ratio < self.LOW_XP_RATE_RATIO:
            logger.info(
                "Low XP rate: observed %.0f XP/h vs expected %.0f XP/h "
                "(ratio %.2f, quest %s)",
                observed, expected, ratio, perf.quest_id,
            )
            return True
        return False

    def should_switch_to_boss(self, boss_xp_reward: int) -> bool:
        """Return True if a boss provides better XP/hour than the current quest.

        Args:
            boss_xp_reward: XP reward from killing the boss.
        """
        perf = self._current
        if perf is None:
            return True  # No active quest — boss is always fine

        current_rate = perf.estimated_xp_per_hour
        if current_rate <= 0:
            return True

        # Assume a boss fight takes ~2 minutes (conservative)
        boss_rate = boss_xp_reward * 30.0  # 30 boss kills/hr if 2 min each
        if boss_rate >= current_rate * self.BOSS_XP_ADVANTAGE_RATIO:
            logger.info(
                "Boss available: estimated %.0f XP/h vs current quest %.0f XP/h",
                boss_rate, current_rate,
            )
            return True
        return False

    def should_switch_to_raid(self) -> bool:
        """Return True if a raid is likely more efficient than the current quest.

        Raids generally provide high XP bursts, so they are almost always
        worth joining when available and level-appropriate.
        """
        logger.info("Raid available — recommending switch (raids are high-XP events)")
        return True

    def evaluate(self) -> Optional[RouteChangeReason]:
        """Run a full evaluation and return the reason for a route change, if any.

        Call this periodically (e.g. every combat tick or on quest start) to
        check if the current route should be adjusted.

        Returns:
            A RouteChangeReason if a switch is warranted, or None to stay.
        """
        if self.is_overcrowded():
            return RouteChangeReason.OVERCROWDED
        if self.is_xp_rate_low():
            return RouteChangeReason.LOW_XP_RATE
        return None

    def mark_quest_skipped(self, quest_id: str) -> None:
        """Mark a quest as skipped so it won't be re-suggested this cycle.

        Args:
            quest_id: Quest ID to skip.
        """
        self._skipped_quest_ids.add(quest_id)
        logger.debug("Quest %s added to skip list", quest_id)

    def is_quest_skipped(self, quest_id: str) -> bool:
        """Return True if the quest has been skipped this cycle.

        Args:
            quest_id: Quest ID to check.
        """
        return quest_id in self._skipped_quest_ids

    @property
    def current_kill_rate(self) -> float:
        """Current kills per minute, or 0 if no data."""
        if self._current is None:
            return 0.0
        return self._current.kill_rate

    @property
    def current_estimated_xp_per_hour(self) -> float:
        """Estimated XP/hour based on current quest performance."""
        if self._current is None:
            return 0.0
        return self._current.estimated_xp_per_hour

    # ── Internal helpers ────────────────────────────────────────────

    def _expected_xp_per_hour(self, perf: _QuestPerformance) -> float:
        """Compute the expected XP/hour at baseline kill speed."""
        if perf.required_kills <= 0:
            return 0.0
        minutes_per_quest = perf.required_kills / self.BASELINE_KILLS_PER_MINUTE
        if minutes_per_quest <= 0:
            return 0.0
        quests_per_hour = 60.0 / minutes_per_quest
        return quests_per_hour * perf.xp_reward

    def _observed_xp_per_hour(self) -> Optional[float]:
        """Compute observed XP/hour from recent XP snapshots.

        Uses the oldest and newest snapshots to calculate the rate.  Level
        transitions are accounted for: each full level equals 100% XP.

        Returns:
            Observed XP/hour in "level-percent" units converted to estimated
            raw XP, or None if insufficient data.
        """
        if len(self._xp_snapshots) < 2:
            return None

        first = self._xp_snapshots[0]
        last = self._xp_snapshots[-1]
        dt_hours = (last.timestamp - first.timestamp) / 3600.0
        if dt_hours <= 0:
            return None

        # Cumulative XP as level-percent (100 = one full level)
        total_pct = (last.level - first.level) * 100.0 + (last.xp_percent - first.xp_percent)
        pct_per_hour = total_pct / dt_hours

        # Convert to approximate raw XP.  We don't have the exact XP-per-level
        # curve, so use the current quest's reward as a rough calibration: if
        # the quest is worth N XP and gives ~2% of a level, then 1% ≈ N/2.
        perf = self._current
        if perf is not None and perf.xp_reward > 0 and perf.required_kills > 0:
            # Rough: one quest = xp_reward and ≈ 2% of a level (conservative)
            xp_per_pct = perf.xp_reward / 2.0
            return pct_per_hour * xp_per_pct

        return None
