"""Quest database: loads quest data from config/quests.json and provides query methods."""

import json
import logging
import os
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Quest:
    """A single quest entry from the database."""

    id: str
    name: str
    sea: str
    island: str
    npc_name: str
    level_required: int
    mob_target: str
    kill_count: int
    xp_reward: int
    is_boss: bool


class QuestDB:
    """Loads and queries the quest database from config/quests.json.

    Provides lookup methods for finding quests by level, sea, and island.
    """

    def __init__(self, quest_file: Optional[str] = None) -> None:
        """Initialize the quest database.

        Args:
            quest_file: Path to quests.json. Defaults to config/quests.json
                        relative to the project root.
        """
        if quest_file is None:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            quest_file = os.path.join(project_root, "config", "quests.json")

        self._quests: list[Quest] = []
        self._load(quest_file)

    def _load(self, quest_file: str) -> None:
        """Load quests from a JSON file.

        Args:
            quest_file: Path to the quests JSON file.
        """
        with open(quest_file, "r") as f:
            data = json.load(f)

        for entry in data["quests"]:
            quest = Quest(
                id=entry["id"],
                name=entry["name"],
                sea=entry["sea"],
                island=entry["island"],
                npc_name=entry["npc_name"],
                level_required=entry["level_required"],
                mob_target=entry["mob_target"],
                kill_count=entry["kill_count"],
                xp_reward=entry["xp_reward"],
                is_boss=entry["is_boss"],
            )
            self._quests.append(quest)

        logger.info("Loaded %d quests from %s", len(self._quests), quest_file)

    @property
    def all_quests(self) -> list[Quest]:
        """Return all quests in the database."""
        return list(self._quests)

    def get_quests_for_sea(self, sea: str) -> list[Quest]:
        """Return all quests for a given sea.

        Args:
            sea: 'First', 'Second', or 'Third'.

        Returns:
            List of quests in that sea, sorted by level_required.
        """
        return sorted(
            [q for q in self._quests if q.sea == sea],
            key=lambda q: q.level_required,
        )

    def get_quests_for_island(self, island: str) -> list[Quest]:
        """Return all quests on a given island.

        Args:
            island: Island name (e.g. 'Jungle', 'Kingdom of Rose').

        Returns:
            List of quests on that island, sorted by level_required.
        """
        return sorted(
            [q for q in self._quests if q.island == island],
            key=lambda q: q.level_required,
        )

    def get_quest_by_id(self, quest_id: str) -> Optional[Quest]:
        """Look up a quest by its ID.

        Args:
            quest_id: Quest ID string (e.g. 'q_001').

        Returns:
            The Quest, or None if not found.
        """
        for q in self._quests:
            if q.id == quest_id:
                return q
        return None

    def get_best_quest(self, level: int, sea: str) -> Optional[Quest]:
        """Return the optimal non-boss quest for a given level and sea.

        Picks the highest-level quest the player qualifies for in the
        specified sea.  Boss quests are excluded because they are less
        reliable for continuous grinding (spawn timers, higher difficulty).

        Args:
            level: Player's current level.
            sea: Current sea ('First', 'Second', or 'Third').

        Returns:
            The best Quest for grinding, or None if no quest is available.
        """
        candidates = [
            q
            for q in self._quests
            if q.sea == sea and q.level_required <= level and not q.is_boss
        ]
        if not candidates:
            return None

        # Pick the quest with the highest level requirement the player can do
        return max(candidates, key=lambda q: q.level_required)

    def get_available_quests(self, level: int, sea: str) -> list[Quest]:
        """Return all quests available at a given level and sea, sorted by level.

        Args:
            level: Player's current level.
            sea: Current sea ('First', 'Second', or 'Third').

        Returns:
            List of available quests sorted by level_required ascending.
        """
        return sorted(
            [q for q in self._quests if q.sea == sea and q.level_required <= level],
            key=lambda q: q.level_required,
        )
