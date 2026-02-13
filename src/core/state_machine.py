"""Bot finite state machine for orchestrating behavior across grinding states."""

import logging
import time
from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class BotState(Enum):
    """All possible bot states."""

    IDLE = auto()
    TRAVELING = auto()
    QUEST_ACCEPT = auto()
    COMBAT = auto()
    QUEST_TURNIN = auto()
    STAT_ALLOCATE = auto()
    DEAD = auto()
    DISCONNECTED = auto()
    SEA_TRANSITION = auto()


class StateHandler(ABC):
    """Base class for state-specific behavior.

    Each state implements enter(), update(), and exit() methods.
    update() returns the next state to transition to, or None to stay.
    """

    @abstractmethod
    def enter(self) -> None:
        """Called once when entering this state."""

    @abstractmethod
    def update(self) -> Optional[BotState]:
        """Called every tick while in this state.

        Returns:
            The next BotState to transition to, or None to remain in this state.
        """

    @abstractmethod
    def exit(self) -> None:
        """Called once when leaving this state."""


class DefaultStateHandler(StateHandler):
    """Default no-op handler for states that haven't been registered yet.

    Logs a warning and stays in the current state until a real handler
    is registered.
    """

    def __init__(self, state: BotState) -> None:
        self._state = state

    def enter(self) -> None:
        logger.warning("No handler registered for state %s (using default)", self._state.name)

    def update(self) -> Optional[BotState]:
        return None

    def exit(self) -> None:
        pass


class BotStateMachine:
    """Finite state machine that orchestrates the bot's behavior.

    States are driven by registered StateHandler instances. Each tick,
    the current handler's update() is called. If it returns a new state,
    the machine transitions: calling exit() on the old handler and
    enter() on the new one.

    Usage:
        sm = BotStateMachine()
        sm.register_handler(BotState.IDLE, my_idle_handler)
        sm.register_handler(BotState.COMBAT, my_combat_handler)
        sm.start(BotState.IDLE)

        while running:
            sm.tick()
    """

    def __init__(self) -> None:
        self._handlers: dict[BotState, StateHandler] = {}
        self._current_state: BotState = BotState.IDLE
        self._started: bool = False
        self._transition_log: list[dict[str, object]] = []
        self._on_transition: Optional[Callable[[BotState, BotState], None]] = None

    @property
    def current_state(self) -> BotState:
        """The current bot state."""
        return self._current_state

    @property
    def transition_log(self) -> list[dict[str, object]]:
        """Log of all state transitions with timestamps."""
        return list(self._transition_log)

    def register_handler(self, state: BotState, handler: StateHandler) -> None:
        """Register a handler for a specific state.

        Args:
            state: The state this handler manages.
            handler: The StateHandler instance.
        """
        self._handlers[state] = handler
        logger.debug("Registered handler for state %s: %s", state.name, type(handler).__name__)

    def set_on_transition(self, callback: Callable[[BotState, BotState], None]) -> None:
        """Set a callback that fires on every state transition.

        Args:
            callback: Function(from_state, to_state) called after transition completes.
        """
        self._on_transition = callback

    def _get_handler(self, state: BotState) -> StateHandler:
        """Get the handler for a state, falling back to DefaultStateHandler."""
        if state not in self._handlers:
            self._handlers[state] = DefaultStateHandler(state)
        return self._handlers[state]

    def start(self, initial_state: BotState = BotState.IDLE) -> None:
        """Start the state machine in the given initial state.

        Args:
            initial_state: The state to begin in.
        """
        self._current_state = initial_state
        self._started = True
        self._log_transition(None, initial_state)
        handler = self._get_handler(initial_state)
        handler.enter()
        logger.info("State machine started in state %s", initial_state.name)

    def tick(self) -> None:
        """Run one update cycle of the current state.

        Calls the current handler's update(). If it returns a new state,
        performs the transition (exit old, enter new).
        """
        if not self._started:
            logger.warning("tick() called before start(); call start() first")
            return

        handler = self._get_handler(self._current_state)
        next_state = handler.update()

        if next_state is not None and next_state != self._current_state:
            self._transition(next_state)

    def force_transition(self, new_state: BotState) -> None:
        """Force an immediate transition to a new state.

        Useful for external events like death or disconnect that should
        override normal state flow.

        Args:
            new_state: The state to transition to.
        """
        if not self._started:
            logger.warning("force_transition() called before start()")
            return

        if new_state != self._current_state:
            self._transition(new_state)

    def _transition(self, new_state: BotState) -> None:
        """Execute a state transition: exit old, enter new.

        Args:
            new_state: The state to transition to.
        """
        old_state = self._current_state
        old_handler = self._get_handler(old_state)
        new_handler = self._get_handler(new_state)

        logger.info("State transition: %s -> %s", old_state.name, new_state.name)

        old_handler.exit()
        self._current_state = new_state
        self._log_transition(old_state, new_state)
        new_handler.enter()

        if self._on_transition is not None:
            self._on_transition(old_state, new_state)

    def _log_transition(self, from_state: Optional[BotState], to_state: BotState) -> None:
        """Record a state transition with timestamp.

        Args:
            from_state: The state being left (None for initial state).
            to_state: The state being entered.
        """
        entry: dict[str, object] = {
            "timestamp": time.time(),
            "from": from_state.name if from_state else None,
            "to": to_state.name,
        }
        self._transition_log.append(entry)
