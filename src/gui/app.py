"""GUI: main window with start/stop/pause controls using customtkinter."""

import logging
import threading
import time
from tkinter import messagebox
from typing import Optional

import customtkinter as ctk

from src.core.anti_afk import AntiAFK
from src.core.grinder import Grinder
from src.core.state_machine import BotState

logger = logging.getLogger(__name__)

# Map BotState enum values to human-readable labels
_STATE_LABELS: dict[BotState, str] = {
    BotState.IDLE: "Idle",
    BotState.TRAVELING: "Traveling",
    BotState.QUEST_ACCEPT: "Accepting Quest",
    BotState.COMBAT: "Combat",
    BotState.QUEST_TURNIN: "Turning In Quest",
    BotState.STAT_ALLOCATE: "Allocating Stats",
    BotState.DEAD: "Dead",
    BotState.DISCONNECTED: "Disconnected",
    BotState.SEA_TRANSITION: "Sea Transition",
}

# Colors for state indicator
_STATE_COLORS: dict[BotState, str] = {
    BotState.IDLE: "#3B8ED0",
    BotState.TRAVELING: "#D0A03B",
    BotState.QUEST_ACCEPT: "#3BD0A0",
    BotState.COMBAT: "#D04040",
    BotState.QUEST_TURNIN: "#3BD0A0",
    BotState.STAT_ALLOCATE: "#A03BD0",
    BotState.DEAD: "#808080",
    BotState.DISCONNECTED: "#D07030",
    BotState.SEA_TRANSITION: "#D0A03B",
}

# Poll interval for UI updates (ms)
_UI_POLL_INTERVAL_MS = 500


class BotGUI(ctk.CTk):
    """Desktop GUI for the Blox Fruits Grinder bot.

    Provides Start, Stop, and Pause buttons to control the grinder loop.
    Displays current bot state and runs the bot on a separate thread so
    the GUI remains responsive.

    Args:
        grinder: Optional pre-built Grinder instance. Created automatically if None.
        anti_afk: Optional pre-built AntiAFK instance. Created automatically if None.
    """

    def __init__(
        self,
        grinder: Optional[Grinder] = None,
        anti_afk: Optional[AntiAFK] = None,
    ) -> None:
        super().__init__()

        # Dark theme
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Blox Fruits Grinder")
        self.geometry("480x280")
        self.resizable(False, False)

        # Bot subsystems
        self._grinder = grinder or Grinder()
        self._anti_afk = anti_afk or AntiAFK()

        # Thread tracking
        self._bot_thread: Optional[threading.Thread] = None
        self._paused = False

        # Build the UI
        self._build_ui()

        # Intercept window close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Start polling for state updates
        self.after(_UI_POLL_INTERVAL_MS, self._poll_state)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Build all GUI widgets."""
        # Title label
        title = ctk.CTkLabel(
            self,
            text="Blox Fruits Grinder",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        title.pack(pady=(18, 4))

        # State indicator frame
        state_frame = ctk.CTkFrame(self, fg_color="transparent")
        state_frame.pack(pady=(4, 12))

        ctk.CTkLabel(state_frame, text="State:", font=ctk.CTkFont(size=14)).pack(
            side="left", padx=(0, 6)
        )

        self._state_label = ctk.CTkLabel(
            state_frame,
            text="Stopped",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#808080",
        )
        self._state_label.pack(side="left")

        # Button frame
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(pady=(0, 12))

        self._start_btn = ctk.CTkButton(
            btn_frame,
            text="Start",
            width=120,
            command=self._on_start,
            fg_color="#2FA572",
            hover_color="#1F7A52",
        )
        self._start_btn.pack(side="left", padx=6)

        self._pause_btn = ctk.CTkButton(
            btn_frame,
            text="Pause",
            width=120,
            command=self._on_pause,
            fg_color="#D0A03B",
            hover_color="#A07B20",
            state="disabled",
        )
        self._pause_btn.pack(side="left", padx=6)

        self._stop_btn = ctk.CTkButton(
            btn_frame,
            text="Stop",
            width=120,
            command=self._on_stop,
            fg_color="#D04040",
            hover_color="#A02020",
            state="disabled",
        )
        self._stop_btn.pack(side="left", padx=6)

        # Session info
        self._info_label = ctk.CTkLabel(
            self,
            text="Press Start to begin grinding.",
            font=ctk.CTkFont(size=12),
            text_color="#AAAAAA",
        )
        self._info_label.pack(pady=(0, 8))

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        """Start the grinder on a background thread."""
        if self._bot_thread is not None and self._bot_thread.is_alive():
            return

        self._paused = False
        self._grinder._running = True

        self._bot_thread = threading.Thread(
            target=self._run_bot,
            name="GrinderThread",
            daemon=True,
        )
        self._bot_thread.start()
        self._anti_afk.start()

        self._start_btn.configure(state="disabled")
        self._pause_btn.configure(state="normal", text="Pause")
        self._stop_btn.configure(state="normal")
        self._info_label.configure(text="Bot is running...")

        logger.info("GUI: bot started")

    def _on_pause(self) -> None:
        """Toggle pause state."""
        if not self._grinder.is_running:
            return

        self._paused = not self._paused

        if self._paused:
            self._pause_btn.configure(text="Resume")
            self._state_label.configure(text="Paused", text_color="#D0A03B")
            self._info_label.configure(text="Bot paused. Press Resume to continue.")
            logger.info("GUI: bot paused")
        else:
            self._pause_btn.configure(text="Pause")
            self._info_label.configure(text="Bot is running...")
            logger.info("GUI: bot resumed")

    def _on_stop(self) -> None:
        """Stop the grinder."""
        self._paused = False
        self._grinder.stop()
        self._anti_afk.stop()

        self._start_btn.configure(state="normal")
        self._pause_btn.configure(state="disabled", text="Pause")
        self._stop_btn.configure(state="disabled")
        self._state_label.configure(text="Stopped", text_color="#808080")
        self._info_label.configure(text="Bot stopped.")

        logger.info("GUI: bot stopped")

    # ------------------------------------------------------------------
    # Background bot thread
    # ------------------------------------------------------------------

    def _run_bot(self) -> None:
        """Entry point for the grinder background thread."""
        try:
            grinder = self._grinder
            grinder._running = True
            grinder._session_start = time.monotonic()
            grinder._quests_completed = 0
            grinder._total_kills = 0

            grinder.player_state.update()
            grinder._level_at_start = grinder.player_state.level
            grinder._xp_at_start = grinder.player_state.xp_percent
            grinder._state_machine.start(BotState.IDLE)

            logger.info(
                "Grinder started: level=%d sea=%s island=%s",
                grinder.player_state.level,
                grinder.player_state.sea,
                grinder.player_state.island,
            )

            while grinder._running:
                if self._paused:
                    time.sleep(0.5)
                    continue
                grinder._state_machine.tick()
                time.sleep(0.1)

        except Exception:
            logger.exception("Grinder thread crashed")
        finally:
            # Ensure UI reflects stopped state
            self.after(0, self._on_stop)

    # ------------------------------------------------------------------
    # Periodic UI polling
    # ------------------------------------------------------------------

    def _poll_state(self) -> None:
        """Update the state label from the grinder's current state."""
        if self._grinder.is_running and not self._paused:
            state = self._grinder.state_machine.current_state
            label = _STATE_LABELS.get(state, state.name)
            color = _STATE_COLORS.get(state, "#FFFFFF")
            self._state_label.configure(text=label, text_color=color)

        # Check if thread died unexpectedly
        if (
            self._bot_thread is not None
            and not self._bot_thread.is_alive()
            and self._grinder.is_running
        ):
            self._on_stop()

        self.after(_UI_POLL_INTERVAL_MS, self._poll_state)

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        """Handle window close: prompt if bot is running."""
        if self._grinder.is_running:
            confirm = messagebox.askyesno(
                "Confirm Exit",
                "The bot is still running. Are you sure you want to quit?",
                parent=self,
            )
            if not confirm:
                return
            self._grinder.stop()
            self._anti_afk.stop()

        self.destroy()
