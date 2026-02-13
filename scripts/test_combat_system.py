"""Test script for the CombatSystem module.

Verifies that the CombatSystem class can be instantiated and its methods
are callable. Full combat testing requires the Roblox client to be running.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision.screen_capture import ScreenCapture
from src.automation.input_controller import InputController
from src.vision.template_matcher import TemplateMatcher
from src.core.player_state import PlayerState
from src.combat.combat_system import CombatSystem, EnemyTarget


def main() -> None:
    """Run basic CombatSystem tests."""
    print("=== CombatSystem Module Test ===\n")

    # 1. Instantiate with shared dependencies
    screen = ScreenCapture()
    controller = InputController()
    matcher = TemplateMatcher(screen)
    player = PlayerState(screen)
    combat = CombatSystem(
        input_controller=controller,
        screen_capture=screen,
        template_matcher=matcher,
        player_state=player,
    )
    print("[OK] CombatSystem instantiated with dependencies")

    # 2. Verify default-instantiation works
    combat_default = CombatSystem()
    print("[OK] CombatSystem instantiated with defaults")

    # 3. Test find_enemy with a live screenshot (returns None or EnemyTarget)
    screenshot = screen.capture_full()
    enemy = combat.find_enemy(screenshot)
    if enemy is not None:
        print(f"[OK] Found enemy: {enemy}")
    else:
        print("[OK] No enemy found on screen (expected when game is not running)")

    # 4. Test EnemyTarget creation
    test_target = EnemyTarget(x=960, y=400, width=60)
    assert test_target.x == 960
    assert test_target.y == 400
    assert test_target.width == 60
    print(f"[OK] EnemyTarget created: {test_target}")

    # 5. Test is_enemy_dead on a mock target (should return True when no enemy visible)
    dead = combat.is_enemy_dead(test_target)
    print(f"[OK] is_enemy_dead for test target: {dead}")

    # 6. Verify combat_loop is callable with a stop check
    # Run with required_kills=0 to verify it exits immediately
    killed = combat.combat_loop(required_kills=0)
    assert killed == 0
    print("[OK] combat_loop with 0 kills exits immediately")

    print("\n=== All CombatSystem tests passed ===")
    print("NOTE: Full combat testing requires the Roblox client to be running.")

    screen.close()


if __name__ == "__main__":
    main()
