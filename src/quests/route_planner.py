"""Route planner: loads leveling routes and recommends the best quest for a given level."""

import json
import logging
import os
from dataclasses import dataclass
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
