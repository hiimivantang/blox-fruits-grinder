"""Blox Fruits Grinder Bot - Main Entry Point."""

import argparse
import logging
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blox Fruits Max Level Grinder Bot"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the GUI dashboard",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.json",
        help="Path to the settings config file (default: config/settings.json)",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args()

    if args.headless:
        from src.core.grinder import Grinder

        grinder = Grinder()
        grinder.start()
    else:
        from src.gui.app import BotGUI

        app = BotGUI()
        app.mainloop()


if __name__ == "__main__":
    main()
