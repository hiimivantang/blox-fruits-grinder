"""Test script for PlayerState: validates HP parsing, bar fill measurement, and live state reading."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

from src.core.player_state import PlayerState


def test_hp_text_parsing() -> None:
    """Test the static HP text parser with various OCR outputs."""
    print("=== HP Text Parsing Tests ===")

    cases: list[tuple[str, tuple[int, int] | None]] = [
        ("1234 / 5678", (1234, 5678)),
        ("1234/5678", (1234, 5678)),
        ("500 | 1000", (500, 1000)),
        ("O23/l00", (23, 100)),  # OCR artifacts: O->0, l->1
        ("abc", None),
        ("", None),
        ("12345 / 12345", (12345, 12345)),
    ]

    passed = 0
    for text, expected in cases:
        result = PlayerState._parse_hp_text(text)
        status = "PASS" if result == expected else "FAIL"
        if status == "PASS":
            passed += 1
        print(f"  [{status}] parse_hp_text({text!r}) = {result}  (expected {expected})")

    print(f"  {passed}/{len(cases)} passed\n")


def test_bar_fill_measurement() -> None:
    """Test bar fill measurement with synthetic bar images."""
    print("=== Bar Fill Measurement Tests ===")

    # Create a synthetic health bar: left half green, right half black
    bar = np.zeros((20, 200, 3), dtype=np.uint8)
    # Fill left half with green (BGR: 0, 200, 0)
    bar[:, :100] = [0, 200, 0]

    from src.core.player_state import HP_BAR_HSV_LOW, HP_BAR_HSV_HIGH
    fill = PlayerState._measure_bar_fill(bar, HP_BAR_HSV_LOW, HP_BAR_HSV_HIGH)
    status = "PASS" if 0.45 <= fill <= 0.55 else "FAIL"
    print(f"  [{status}] 50% green bar -> fill={fill:.2f} (expected ~0.50)")

    # Full bar
    full_bar = np.zeros((20, 200, 3), dtype=np.uint8)
    full_bar[:, :] = [0, 200, 0]
    fill_full = PlayerState._measure_bar_fill(full_bar, HP_BAR_HSV_LOW, HP_BAR_HSV_HIGH)
    status = "PASS" if fill_full >= 0.95 else "FAIL"
    print(f"  [{status}] 100% green bar -> fill={fill_full:.2f} (expected ~1.00)")

    # Empty bar
    empty_bar = np.zeros((20, 200, 3), dtype=np.uint8)
    fill_empty = PlayerState._measure_bar_fill(empty_bar, HP_BAR_HSV_LOW, HP_BAR_HSV_HIGH)
    status = "PASS" if fill_empty <= 0.05 else "FAIL"
    print(f"  [{status}] 0% bar -> fill={fill_empty:.2f} (expected ~0.00)")

    # XP bar test (blue/cyan)
    from src.core.player_state import XP_BAR_HSV_LOW, XP_BAR_HSV_HIGH
    xp_bar = np.zeros((8, 400, 3), dtype=np.uint8)
    # Fill 75% with cyan (BGR: 200, 200, 0)
    xp_bar[:, :300] = [200, 200, 0]
    fill_xp = PlayerState._measure_bar_fill(xp_bar, XP_BAR_HSV_LOW, XP_BAR_HSV_HIGH)
    status = "PASS" if 0.70 <= fill_xp <= 0.80 else "FAIL"
    print(f"  [{status}] 75% cyan XP bar -> fill={fill_xp:.2f} (expected ~0.75)")

    print()


def test_live_state() -> None:
    """Test live state reading from screen (requires Roblox to be visible)."""
    print("=== Live State Reading ===")
    print("  (Requires Blox Fruits to be visible on screen)")

    state = PlayerState()
    try:
        state.update()
        print(f"  Level: {state.level}")
        print(f"  HP: {state.hp} / {state.max_hp}")
        print(f"  XP Progress: {state.xp_percent}%")
    except Exception as e:
        print(f"  Live test skipped: {e}")

    print()


if __name__ == "__main__":
    test_hp_text_parsing()
    test_bar_fill_measurement()

    if "--live" in sys.argv:
        test_live_state()
    else:
        print("Tip: Run with --live to test against the actual game screen.")
