"""Blox Fruits Grinder Bot - Main Entry Point."""

import argparse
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
    args = parse_args()
    print(f"Blox Fruits Grinder Bot starting (headless={args.headless}, config={args.config})")


if __name__ == "__main__":
    main()
