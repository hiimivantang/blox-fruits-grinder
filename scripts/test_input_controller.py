"""Test script for InputController — moves the mouse and presses a key.

Run: python scripts/test_input_controller.py
(Give yourself 3 seconds to switch to a safe window before inputs start.)
"""

import sys
import time

sys.path.insert(0, ".")

from src.automation.input_controller import InputController


def main() -> None:
    controller = InputController(min_delay_ms=50, max_delay_ms=150)

    print("InputController test — you have 3 seconds to focus the target window...")
    time.sleep(3)

    # Test 1: move mouse to center-ish area
    print("Moving mouse to (960, 540)...")
    controller.move_to(960, 540)

    # Test 2: click
    print("Clicking at (960, 540)...")
    controller.click(960, 540)

    # Test 3: press a harmless key
    print("Pressing space key...")
    controller.key_press("space")

    # Test 4: hold a key briefly
    print("Holding 'w' for 0.3 seconds...")
    controller.key_hold("w", duration=0.3)

    # Test 5: key combo
    print("Pressing Shift+A combo...")
    controller.key_combo(["shift", "a"])

    # Test 6: type text
    print("Typing 'hello'...")
    controller.type_text("hello")

    # Test 7: drag
    print("Dragging from (400,400) to (600,400)...")
    controller.drag(400, 400, 600, 400, duration=0.5)

    print("\nAll InputController tests completed successfully!")


if __name__ == "__main__":
    main()
