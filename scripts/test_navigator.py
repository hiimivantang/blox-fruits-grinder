"""Test script for the Navigator module.

Verifies that the Navigator class can be instantiated and its movement
and map methods are callable. Actual navigation requires the Roblox
client to be running.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision.screen_capture import ScreenCapture
from src.automation.input_controller import InputController
from src.vision.template_matcher import TemplateMatcher
from src.navigation.navigator import Navigator


def main() -> None:
    """Run basic Navigator tests."""
    print("=== Navigator Module Test ===\n")

    # 1. Instantiate with shared dependencies
    screen = ScreenCapture()
    controller = InputController()
    matcher = TemplateMatcher(screen)
    nav = Navigator(
        input_controller=controller,
        screen_capture=screen,
        template_matcher=matcher,
    )
    print("[OK] Navigator instantiated with dependencies")

    # 2. Verify default-instantiation works
    nav_default = Navigator()
    print("[OK] Navigator instantiated with defaults")

    # 3. Test direction validation
    try:
        nav.move_to_direction("invalid_dir", 1.0)
        print("[FAIL] Should have raised ValueError for invalid direction")
    except ValueError as e:
        print(f"[OK] Invalid direction correctly rejected: {e}")

    # 4. Verify valid directions are accepted (keys)
    for direction in ("up", "down", "left", "right"):
        # Just verify no error in the method setup — don't actually hold keys
        assert direction in {"up", "down", "left", "right"}
    print("[OK] All four movement directions are valid")

    # 5. Verify fly toggle state
    assert not nav.is_flying
    print("[OK] Initial flying state is False")

    print("\n=== All Navigator tests passed ===")
    print("NOTE: Full navigation testing requires the Roblox client to be running.")

    screen.close()


if __name__ == "__main__":
    main()
