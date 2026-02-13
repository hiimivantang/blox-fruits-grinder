"""Test script to verify template matching works correctly.

Creates a synthetic test template from a screenshot region, then searches
for it in the full screenshot to validate matching logic.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from src.vision.screen_capture import ScreenCapture
from src.vision.template_matcher import TemplateMatcher


def main() -> None:
    capture = ScreenCapture()
    matcher = TemplateMatcher(screen_capture=capture)

    # Take a full screenshot
    print("Capturing full screen...")
    screenshot = capture.capture_full()
    print(f"  Screenshot shape: {screenshot.shape}")

    # Create a synthetic template by cropping a region from the screenshot
    # This guarantees we'll find a match for testing purposes
    tmpl_x, tmpl_y = 200, 200
    tmpl_w, tmpl_h = 100, 80
    test_template = screenshot[tmpl_y:tmpl_y + tmpl_h, tmpl_x:tmpl_x + tmpl_w]

    # Save the template to assets/templates/ for the matcher to load
    os.makedirs("assets/templates", exist_ok=True)
    template_path = os.path.join("assets", "templates", "test_template.png")
    cv2.imwrite(template_path, test_template)
    print(f"  Saved test template ({tmpl_w}x{tmpl_h}) to {template_path}")

    # Test find() — should find the region we cropped
    print("\nTesting find()...")
    result = matcher.find("test_template", screenshot, threshold=0.8)
    if result is not None:
        print(f"  Found: {result}")
        expected_x = tmpl_x + tmpl_w // 2
        expected_y = tmpl_y + tmpl_h // 2
        print(f"  Expected center: ({expected_x}, {expected_y})")
    else:
        print("  WARNING: Template not found in its source screenshot!")

    # Test find_all()
    print("\nTesting find_all()...")
    results = matcher.find_all("test_template", screenshot, threshold=0.8)
    print(f"  Found {len(results)} match(es)")
    for r in results:
        print(f"    {r}")

    # Test wait_for() with a short timeout (template should be found on first capture)
    print("\nTesting wait_for() (2s timeout)...")
    result = matcher.wait_for("test_template", timeout=2.0, threshold=0.8)
    if result is not None:
        print(f"  Found: {result}")
    else:
        print("  Not found within timeout")

    # Test with a non-existent template
    print("\nTesting find() with non-existent template...")
    try:
        matcher.find("nonexistent_template", screenshot)
        print("  ERROR: Should have raised FileNotFoundError")
    except FileNotFoundError as e:
        print(f"  Correctly raised FileNotFoundError: {e}")

    # Clean up test template
    os.remove(template_path)
    print(f"\nCleaned up {template_path}")

    capture.close()
    print("Done!")


if __name__ == "__main__":
    main()
