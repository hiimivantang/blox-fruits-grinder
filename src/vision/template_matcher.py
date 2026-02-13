"""Template matching module using OpenCV for detecting UI elements on screen."""

import os
import time
from typing import Optional

import cv2
import numpy as np

from src.vision.screen_capture import ScreenCapture


class MatchResult:
    """Represents a single template match result."""

    def __init__(self, x: int, y: int, confidence: float) -> None:
        self.x = x
        self.y = y
        self.confidence = confidence

    def __repr__(self) -> str:
        return f"MatchResult(x={self.x}, y={self.y}, confidence={self.confidence:.3f})"


class TemplateMatcher:
    """Detects UI elements on screen using OpenCV template matching.

    Loads template images from assets/templates/ and finds them in screenshots.
    Supports multiple resolution scaling (templates created at 1920x1080).
    """

    TEMPLATE_DIR = os.path.join("assets", "templates")
    BASE_WIDTH = 1920
    BASE_HEIGHT = 1080

    def __init__(self, screen_capture: Optional[ScreenCapture] = None) -> None:
        """Initialize template matcher.

        Args:
            screen_capture: ScreenCapture instance for taking screenshots.
                           If None, creates a new one.
        """
        self._screen = screen_capture or ScreenCapture()
        self._templates: dict[str, np.ndarray] = {}

    def _load_template(self, template_name: str) -> np.ndarray:
        """Load a template image from disk, caching it for reuse.

        Args:
            template_name: Name of the template file (without extension searches
                          for .png, .jpg, .jpeg).

        Returns:
            Template image as BGR numpy array.

        Raises:
            FileNotFoundError: If no matching template file is found.
        """
        if template_name in self._templates:
            return self._templates[template_name]

        extensions = [".png", ".jpg", ".jpeg"]

        # Check if template_name already has an extension
        _, ext = os.path.splitext(template_name)
        if ext.lower() in extensions:
            path = os.path.join(self.TEMPLATE_DIR, template_name)
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is not None:
                    self._templates[template_name] = img
                    return img
            raise FileNotFoundError(f"Template not found: {path}")

        # Try each extension
        for extension in extensions:
            path = os.path.join(self.TEMPLATE_DIR, template_name + extension)
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is not None:
                    self._templates[template_name] = img
                    return img

        raise FileNotFoundError(
            f"Template '{template_name}' not found in {self.TEMPLATE_DIR} "
            f"(tried extensions: {extensions})"
        )

    def _scale_template(self, template: np.ndarray, screenshot: np.ndarray) -> np.ndarray:
        """Scale a template image to match the current screen resolution.

        Templates are authored at 1920x1080. If the screenshot has a different
        resolution, the template is scaled proportionally.

        Args:
            template: Template image (BGR numpy array).
            screenshot: Current screenshot to match resolution against.

        Returns:
            Scaled template image.
        """
        screen_h, screen_w = screenshot.shape[:2]
        if screen_w == self.BASE_WIDTH and screen_h == self.BASE_HEIGHT:
            return template

        scale_x = screen_w / self.BASE_WIDTH
        scale_y = screen_h / self.BASE_HEIGHT
        tmpl_h, tmpl_w = template.shape[:2]
        new_w = max(1, int(tmpl_w * scale_x))
        new_h = max(1, int(tmpl_h * scale_y))
        return cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def find(
        self,
        template_name: str,
        screenshot: np.ndarray,
        threshold: float = 0.8,
    ) -> Optional[MatchResult]:
        """Find the best match of a template in a screenshot.

        Args:
            template_name: Name of the template file in assets/templates/.
            screenshot: Screenshot image as BGR numpy array.
            threshold: Minimum confidence to accept a match (0.0 to 1.0).

        Returns:
            MatchResult with center coordinates and confidence, or None if
            no match meets the threshold.
        """
        template = self._load_template(template_name)
        scaled = self._scale_template(template, screenshot)
        tmpl_h, tmpl_w = scaled.shape[:2]

        result = cv2.matchTemplate(screenshot, scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val >= threshold:
            center_x = max_loc[0] + tmpl_w // 2
            center_y = max_loc[1] + tmpl_h // 2
            return MatchResult(center_x, center_y, float(max_val))

        return None

    def find_all(
        self,
        template_name: str,
        screenshot: np.ndarray,
        threshold: float = 0.8,
    ) -> list[MatchResult]:
        """Find all matches of a template in a screenshot.

        Uses non-maximum suppression to avoid overlapping detections.

        Args:
            template_name: Name of the template file in assets/templates/.
            screenshot: Screenshot image as BGR numpy array.
            threshold: Minimum confidence to accept matches (0.0 to 1.0).

        Returns:
            List of MatchResult objects for all matches above threshold.
        """
        template = self._load_template(template_name)
        scaled = self._scale_template(template, screenshot)
        tmpl_h, tmpl_w = scaled.shape[:2]

        result = cv2.matchTemplate(screenshot, scaled, cv2.TM_CCOEFF_NORMED)
        locations = np.where(result >= threshold)

        matches: list[MatchResult] = []
        for pt_y, pt_x in zip(*locations):
            center_x = int(pt_x) + tmpl_w // 2
            center_y = int(pt_y) + tmpl_h // 2
            confidence = float(result[pt_y, pt_x])
            matches.append(MatchResult(center_x, center_y, confidence))

        # Non-maximum suppression: remove overlapping matches
        return self._non_max_suppression(matches, tmpl_w, tmpl_h)

    def _non_max_suppression(
        self,
        matches: list[MatchResult],
        tmpl_w: int,
        tmpl_h: int,
    ) -> list[MatchResult]:
        """Remove overlapping match results, keeping the highest confidence.

        Args:
            matches: List of raw match results.
            tmpl_w: Template width (used to determine overlap distance).
            tmpl_h: Template height (used to determine overlap distance).

        Returns:
            Filtered list with overlapping matches removed.
        """
        if not matches:
            return []

        # Sort by confidence descending
        sorted_matches = sorted(matches, key=lambda m: m.confidence, reverse=True)
        kept: list[MatchResult] = []
        min_dist_x = tmpl_w // 2
        min_dist_y = tmpl_h // 2

        for match in sorted_matches:
            is_duplicate = False
            for existing in kept:
                if (abs(match.x - existing.x) < min_dist_x
                        and abs(match.y - existing.y) < min_dist_y):
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(match)

        return kept

    def wait_for(
        self,
        template_name: str,
        timeout: float = 10.0,
        threshold: float = 0.8,
        interval: float = 0.2,
    ) -> Optional[MatchResult]:
        """Repeatedly capture the screen until a template is found or timeout.

        Args:
            template_name: Name of the template to wait for.
            timeout: Maximum time in seconds to wait.
            threshold: Minimum confidence for the match.
            interval: Time in seconds between capture attempts.

        Returns:
            MatchResult if found within timeout, or None.
        """
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            screenshot = self._screen.capture_full()
            match = self.find(template_name, screenshot, threshold)
            if match is not None:
                return match
            time.sleep(interval)
        return None
