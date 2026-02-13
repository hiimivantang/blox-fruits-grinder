"""GUI: main window with start/stop/pause controls, dashboard, log feed, and settings panel."""

import json
import logging
import os
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Any, Optional

import customtkinter as ctk

from src.core.anti_afk import AntiAFK
from src.core.grinder import Grinder
from src.core.state_machine import BotState

logger = logging.getLogger(__name__)

# Path to settings file
_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
    "settings.json",
)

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

# Dashboard stats update interval (ms)
_STATS_UPDATE_INTERVAL_MS = 2000

# Max level in Blox Fruits
_MAX_LEVEL = 2550

# Max log lines to keep in the log feed
_MAX_LOG_LINES = 500

# Log level colors for the log feed
_LOG_LEVEL_COLORS: dict[str, str] = {
    "INFO": "#3B8ED0",
    "WARNING": "#D0A03B",
    "ERROR": "#D04040",
    "CRITICAL": "#D04040",
    "DEBUG": "#808080",
}


class _GUILogHandler(logging.Handler):
    """Logging handler that forwards log records to the GUI log feed.

    Thread-safe: uses the tkinter after() mechanism to update the UI
    from any thread.
    """

    def __init__(self, gui: "BotGUI") -> None:
        super().__init__()
        self._gui = gui

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            level = record.levelname
            self._gui.after(0, self._gui._append_log, msg, level)
        except Exception:
            self.handleError(record)


class BotGUI(ctk.CTk):
    """Desktop GUI for the Blox Fruits Grinder bot.

    Provides Start, Stop, and Pause buttons to control the grinder loop.
    Displays current bot state, real-time stats dashboard, and a live
    log feed. Runs the bot on a separate thread so the GUI remains responsive.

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
        self.geometry("560x580")
        self.resizable(False, False)

        # Bot subsystems
        self._grinder = grinder or Grinder()
        self._anti_afk = anti_afk or AntiAFK()

        # Thread tracking
        self._bot_thread: Optional[threading.Thread] = None
        self._paused = False

        # XP tracking for XP/hour calculation
        self._session_xp_gained: float = 0.0
        self._last_level: int = 0
        self._last_xp_pct: float = 0.0

        # Build the UI
        self._build_ui()

        # Install log handler
        self._log_handler = _GUILogHandler(self)
        self._log_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"))
        logging.getLogger().addHandler(self._log_handler)

        # Intercept window close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Start polling for state updates
        self.after(_UI_POLL_INTERVAL_MS, self._poll_state)
        self.after(_STATS_UPDATE_INTERVAL_MS, self._update_dashboard)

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
        title.pack(pady=(12, 4))

        # State indicator frame
        state_frame = ctk.CTkFrame(self, fg_color="transparent")
        state_frame.pack(pady=(4, 8))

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
        btn_frame.pack(pady=(0, 8))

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

        # Tabview for Dashboard and Log
        self._tabview = ctk.CTkTabview(self, width=530, height=320)
        self._tabview.pack(padx=10, pady=(0, 10), fill="both", expand=True)

        self._tabview.add("Dashboard")
        self._tabview.add("Log")
        self._tabview.add("Settings")

        self._build_dashboard_tab()
        self._build_log_tab()
        self._build_settings_tab()

    def _build_dashboard_tab(self) -> None:
        """Build the Dashboard tab with real-time stats and level progress bar."""
        tab = self._tabview.tab("Dashboard")

        # Stats grid
        stats_frame = ctk.CTkFrame(tab, fg_color="transparent")
        stats_frame.pack(fill="x", padx=10, pady=(8, 4))

        label_font = ctk.CTkFont(size=12)
        value_font = ctk.CTkFont(size=12, weight="bold")

        # Row 0: Level and Sea
        ctk.CTkLabel(stats_frame, text="Level:", font=label_font, anchor="w").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._level_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._level_value.grid(row=0, column=1, sticky="w", padx=(0, 20), pady=2)

        ctk.CTkLabel(stats_frame, text="Sea:", font=label_font, anchor="w").grid(
            row=0, column=2, sticky="w", padx=(0, 6), pady=2
        )
        self._sea_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._sea_value.grid(row=0, column=3, sticky="w", pady=2)

        # Row 1: XP/hour and ETA
        ctk.CTkLabel(stats_frame, text="XP/hour:", font=label_font, anchor="w").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._xp_hr_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._xp_hr_value.grid(row=1, column=1, sticky="w", padx=(0, 20), pady=2)

        ctk.CTkLabel(stats_frame, text="ETA to Max:", font=label_font, anchor="w").grid(
            row=1, column=2, sticky="w", padx=(0, 6), pady=2
        )
        self._eta_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._eta_value.grid(row=1, column=3, sticky="w", pady=2)

        # Row 2: Current quest and kill count
        ctk.CTkLabel(stats_frame, text="Quest:", font=label_font, anchor="w").grid(
            row=2, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._quest_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._quest_value.grid(row=2, column=1, sticky="w", padx=(0, 20), pady=2)

        ctk.CTkLabel(stats_frame, text="Kills:", font=label_font, anchor="w").grid(
            row=2, column=2, sticky="w", padx=(0, 6), pady=2
        )
        self._kills_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._kills_value.grid(row=2, column=3, sticky="w", pady=2)

        # Row 3: Quests completed and session time
        ctk.CTkLabel(stats_frame, text="Quests Done:", font=label_font, anchor="w").grid(
            row=3, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._quests_done_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._quests_done_value.grid(row=3, column=1, sticky="w", padx=(0, 20), pady=2)

        ctk.CTkLabel(stats_frame, text="Session:", font=label_font, anchor="w").grid(
            row=3, column=2, sticky="w", padx=(0, 6), pady=2
        )
        self._session_value = ctk.CTkLabel(stats_frame, text="--", font=value_font, anchor="w")
        self._session_value.grid(row=3, column=3, sticky="w", pady=2)

        # Configure column weights for even spacing
        stats_frame.columnconfigure(1, weight=1)
        stats_frame.columnconfigure(3, weight=1)

        # Level progress bar
        progress_frame = ctk.CTkFrame(tab, fg_color="transparent")
        progress_frame.pack(fill="x", padx=10, pady=(10, 4))

        ctk.CTkLabel(progress_frame, text="Level Progress (1-2550):", font=label_font).pack(
            anchor="w"
        )

        self._level_progress = ctk.CTkProgressBar(progress_frame, width=490, height=18)
        self._level_progress.pack(fill="x", pady=(4, 2))
        self._level_progress.set(0)

        self._progress_label = ctk.CTkLabel(
            progress_frame, text="0 / 2550  (0.0%)", font=ctk.CTkFont(size=11),
            text_color="#AAAAAA",
        )
        self._progress_label.pack(anchor="w")

    def _build_log_tab(self) -> None:
        """Build the Log tab with a scrolling text area for live bot actions."""
        tab = self._tabview.tab("Log")

        self._log_text = tk.Text(
            tab,
            wrap="word",
            bg="#1a1a1a",
            fg="#CCCCCC",
            font=("Courier", 11),
            relief="flat",
            borderwidth=0,
            padx=6,
            pady=6,
            state="disabled",
        )
        scrollbar = ctk.CTkScrollbar(tab, command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y", padx=(0, 2), pady=2)
        self._log_text.pack(side="left", fill="both", expand=True, padx=(2, 0), pady=2)

        # Configure color tags for log levels
        for level_name, color in _LOG_LEVEL_COLORS.items():
            self._log_text.tag_configure(level_name, foreground=color)

        self._log_line_count = 0

    def _build_settings_tab(self) -> None:
        """Build the Settings tab with stat sliders, fruit tier list, and target level."""
        tab = self._tabview.tab("Settings")

        label_font = ctk.CTkFont(size=12)
        value_font = ctk.CTkFont(size=12, weight="bold")

        # Scrollable frame for all settings content
        scroll_frame = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        scroll_frame.pack(fill="both", expand=True, padx=4, pady=4)

        # ── Stat Allocation Ratios ────────────────────────────────
        ctk.CTkLabel(
            scroll_frame, text="Stat Allocation Ratios",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", pady=(4, 6))

        self._stat_sliders: dict[str, ctk.CTkSlider] = {}
        self._stat_labels: dict[str, ctk.CTkLabel] = {}

        for stat_name, display_name in [
            ("defense", "Defense"),
            ("melee", "Melee"),
            ("blox_fruit", "Blox Fruit"),
        ]:
            row = ctk.CTkFrame(scroll_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)

            ctk.CTkLabel(row, text=f"{display_name}:", font=label_font, width=80, anchor="w").pack(
                side="left",
            )

            pct_label = ctk.CTkLabel(row, text="0%", font=value_font, width=40, anchor="e")
            pct_label.pack(side="right")
            self._stat_labels[stat_name] = pct_label

            slider = ctk.CTkSlider(
                row, from_=0, to=100, number_of_steps=100,
                command=lambda val, s=stat_name: self._on_stat_slider_change(s, val),
            )
            slider.pack(side="left", fill="x", expand=True, padx=(4, 4))
            self._stat_sliders[stat_name] = slider

        self._stat_sum_label = ctk.CTkLabel(
            scroll_frame, text="Total: 100%", font=ctk.CTkFont(size=11),
            text_color="#AAAAAA",
        )
        self._stat_sum_label.pack(anchor="w", pady=(2, 8))

        # ── Target Level ──────────────────────────────────────────
        target_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        target_frame.pack(fill="x", pady=(4, 8))

        ctk.CTkLabel(target_frame, text="Target Level:", font=label_font).pack(side="left")

        self._target_level_entry = ctk.CTkEntry(target_frame, width=80, placeholder_text="2550")
        self._target_level_entry.pack(side="left", padx=(8, 0))

        # ── Fruit Tier Preferences ────────────────────────────────
        ctk.CTkLabel(
            scroll_frame, text="Fruit Tier Preferences (best to worst)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", pady=(4, 4))

        ctk.CTkLabel(
            scroll_frame, text="One fruit name per line, ordered best first:",
            font=ctk.CTkFont(size=11), text_color="#AAAAAA",
        ).pack(anchor="w", pady=(0, 4))

        self._fruit_text = tk.Text(
            scroll_frame,
            wrap="word",
            bg="#1a1a1a",
            fg="#CCCCCC",
            font=("Courier", 11),
            relief="flat",
            borderwidth=1,
            highlightthickness=1,
            highlightbackground="#333333",
            padx=6,
            pady=4,
            height=8,
        )
        self._fruit_text.pack(fill="x", pady=(0, 8))

        # ── Save / Load Buttons ───────────────────────────────────
        btn_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(4, 4))

        ctk.CTkButton(
            btn_frame, text="Save Settings", width=140,
            command=self._on_save_settings,
            fg_color="#2FA572", hover_color="#1F7A52",
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_frame, text="Load Settings", width=140,
            command=self._on_load_settings,
            fg_color="#3B8ED0", hover_color="#2A6FA0",
        ).pack(side="left")

        # Load initial values
        self._load_settings_into_ui()

    # ------------------------------------------------------------------
    # Settings helpers
    # ------------------------------------------------------------------

    def _on_stat_slider_change(self, stat_name: str, value: float) -> None:
        """Update the percentage label when a stat slider moves."""
        pct = int(round(value))
        self._stat_labels[stat_name].configure(text=f"{pct}%")
        # Update total
        total = sum(int(round(s.get())) for s in self._stat_sliders.values())
        color = "#AAAAAA" if total == 100 else "#D04040"
        self._stat_sum_label.configure(text=f"Total: {total}%", text_color=color)

    def _load_settings_into_ui(self) -> None:
        """Load settings from config/settings.json and populate UI widgets."""
        try:
            with open(_CONFIG_PATH, "r") as f:
                config: dict[str, Any] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("Could not load settings: %s", e)
            return

        # Stat ratios
        ratios = config.get("stat_ratios", {})
        for stat_name in ("defense", "melee", "blox_fruit"):
            val = ratios.get(stat_name, 0)
            pct = int(round(float(val) * 100))
            if stat_name in self._stat_sliders:
                self._stat_sliders[stat_name].set(pct)
                self._stat_labels[stat_name].configure(text=f"{pct}%")

        # Update total label
        total = sum(int(round(s.get())) for s in self._stat_sliders.values())
        color = "#AAAAAA" if total == 100 else "#D04040"
        self._stat_sum_label.configure(text=f"Total: {total}%", text_color=color)

        # Target level
        target = config.get("target_level", 2550)
        self._target_level_entry.delete(0, "end")
        self._target_level_entry.insert(0, str(target))

        # Fruit tiers
        tiers = config.get("fruit_tiers", [])
        self._fruit_text.delete("1.0", "end")
        if tiers:
            self._fruit_text.insert("1.0", "\n".join(str(t) for t in tiers))

    def _on_load_settings(self) -> None:
        """Reload settings from disk into the UI."""
        self._load_settings_into_ui()
        logger.info("Settings loaded from %s", _CONFIG_PATH)

    def _on_save_settings(self) -> None:
        """Save UI settings to config/settings.json and apply immediately."""
        # Validate stat ratios sum to 100
        stat_pcts: dict[str, int] = {}
        for stat_name in ("defense", "melee", "blox_fruit"):
            stat_pcts[stat_name] = int(round(self._stat_sliders[stat_name].get()))

        total = sum(stat_pcts.values())
        if total != 100:
            messagebox.showwarning(
                "Invalid Ratios",
                f"Stat ratios must sum to 100% (currently {total}%).\n"
                "Please adjust the sliders before saving.",
                parent=self,
            )
            return

        # Parse target level
        try:
            target_level = int(self._target_level_entry.get())
            if target_level < 1 or target_level > _MAX_LEVEL:
                raise ValueError
        except (ValueError, TypeError):
            messagebox.showwarning(
                "Invalid Target Level",
                f"Target level must be between 1 and {_MAX_LEVEL}.",
                parent=self,
            )
            return

        # Parse fruit tiers
        fruit_text = self._fruit_text.get("1.0", "end").strip()
        fruit_tiers = [line.strip() for line in fruit_text.splitlines() if line.strip()]

        # Read existing config to preserve other fields
        try:
            with open(_CONFIG_PATH, "r") as f:
                config: dict[str, Any] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            config = {}

        # Update config
        config["stat_ratios"] = {
            "defense": stat_pcts["defense"] / 100.0,
            "melee": stat_pcts["melee"] / 100.0,
            "blox_fruit": stat_pcts["blox_fruit"] / 100.0,
        }
        config["target_level"] = target_level
        config["fruit_tiers"] = fruit_tiers

        # Write to file
        with open(_CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=2)
            f.write("\n")

        logger.info("Settings saved to %s", _CONFIG_PATH)

        # Apply immediately to live subsystems
        self._apply_settings_to_grinder(config)

    def _apply_settings_to_grinder(self, config: dict[str, Any]) -> None:
        """Push updated settings to the grinder's subsystems immediately."""
        g = self._grinder

        # Update stat allocator ratios
        ratios = config.get("stat_ratios", {})
        g.stat_allocator.set_ratios(ratios)

        logger.info("Settings applied to running bot subsystems")

    # ------------------------------------------------------------------
    # Log feed
    # ------------------------------------------------------------------

    def _append_log(self, message: str, level: str) -> None:
        """Append a log message to the log text area. Called on the main thread."""
        self._log_text.configure(state="normal")
        tag = level if level in _LOG_LEVEL_COLORS else "INFO"
        self._log_text.insert("end", message + "\n", tag)
        self._log_line_count += 1

        # Trim old lines if over limit
        if self._log_line_count > _MAX_LOG_LINES:
            self._log_text.delete("1.0", f"{self._log_line_count - _MAX_LOG_LINES}.0")
            self._log_line_count = _MAX_LOG_LINES

        self._log_text.see("end")
        self._log_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        """Start the grinder on a background thread."""
        if self._bot_thread is not None and self._bot_thread.is_alive():
            return

        self._paused = False
        self._grinder._running = True
        self._session_xp_gained = 0.0
        self._last_level = 0
        self._last_xp_pct = 0.0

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

        logger.info("GUI: bot started")

    def _on_pause(self) -> None:
        """Toggle pause state."""
        if not self._grinder.is_running:
            return

        self._paused = not self._paused

        if self._paused:
            self._pause_btn.configure(text="Resume")
            self._state_label.configure(text="Paused", text_color="#D0A03B")
            logger.info("GUI: bot paused")
        else:
            self._pause_btn.configure(text="Pause")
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

    def _update_dashboard(self) -> None:
        """Update the dashboard stats from the grinder's current data."""
        if self._grinder.is_running:
            g = self._grinder
            ps = g.player_state

            # Level and Sea
            level = ps.level
            sea = ps.sea
            self._level_value.configure(text=str(level) if level > 0 else "--")
            self._sea_value.configure(text=f"{sea} Sea" if sea else "--")

            # Level progress bar
            if level > 0:
                progress = level / _MAX_LEVEL
                self._level_progress.set(progress)
                self._progress_label.configure(
                    text=f"{level} / {_MAX_LEVEL}  ({progress * 100:.1f}%)"
                )

            # XP/hour calculation
            elapsed = g.session_duration
            xp_per_hour = self._calculate_xp_per_hour(level, ps.xp_percent, elapsed)
            if xp_per_hour > 0:
                self._xp_hr_value.configure(text=f"{xp_per_hour:.1f}%")
                # ETA to max: levels remaining expressed in "level-percent" units
                if level < _MAX_LEVEL:
                    remaining_pct = (_MAX_LEVEL - level) * 100 - ps.xp_percent
                    if remaining_pct > 0 and xp_per_hour > 0:
                        hours_left = remaining_pct / xp_per_hour
                        self._eta_value.configure(text=self._format_duration(hours_left * 3600))
                    else:
                        self._eta_value.configure(text="--")
                else:
                    self._eta_value.configure(text="Max!")
            else:
                self._xp_hr_value.configure(text="--")
                self._eta_value.configure(text="--")

            # Current quest
            active_quest = g.quest_manager.active_quest
            selected_quest = g._selected_quest
            quest_name = "--"
            if active_quest is not None:
                quest_name = active_quest.name
            elif selected_quest is not None:
                quest_name = selected_quest.name
            self._quest_value.configure(text=quest_name)

            # Kill count
            self._kills_value.configure(text=str(g.total_kills))

            # Quests completed
            self._quests_done_value.configure(text=str(g.quests_completed))

            # Session time
            self._session_value.configure(text=self._format_duration(elapsed))

        self.after(_STATS_UPDATE_INTERVAL_MS, self._update_dashboard)

    def _calculate_xp_per_hour(self, current_level: int, current_xp_pct: float, elapsed_seconds: float) -> float:
        """Calculate XP gained per hour as a percentage of levels.

        Tracks cumulative XP gained across level-ups. Returns XP%/hour
        where 100% = one full level worth of XP.
        """
        if elapsed_seconds < 1.0 or current_level == 0:
            return 0.0

        # On first call, initialize tracking
        if self._last_level == 0:
            self._last_level = current_level
            self._last_xp_pct = current_xp_pct
            return 0.0

        # Accumulate XP gained since last check
        if current_level > self._last_level:
            # Leveled up: add remaining XP from old level + XP in new level
            xp_delta = (100.0 - self._last_xp_pct) + (current_level - self._last_level - 1) * 100.0 + current_xp_pct
            self._session_xp_gained += xp_delta
        elif current_level == self._last_level:
            xp_delta = current_xp_pct - self._last_xp_pct
            if xp_delta > 0:
                self._session_xp_gained += xp_delta

        self._last_level = current_level
        self._last_xp_pct = current_xp_pct

        hours = elapsed_seconds / 3600.0
        if hours < 0.001:
            return 0.0
        return self._session_xp_gained / hours

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format seconds as a human-readable duration string."""
        if seconds < 0:
            return "--"
        total = int(seconds)
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        if h > 0:
            return f"{h}h {m}m"
        if m > 0:
            return f"{m}m {s}s"
        return f"{s}s"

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

        # Remove log handler before destroying
        logging.getLogger().removeHandler(self._log_handler)

        self.destroy()
