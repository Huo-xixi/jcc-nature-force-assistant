"""Backward-compatible import wrapper for the full shop recognizer.

New code should import :mod:`vision.recognize_shop`. This module remains so
older scripts and coursework links do not break.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from vision.recognize_shop import (  # noqa: F401
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    catalog,
    load_manifest,
    load_templates,
    main,
)
from vision.recognize_shop import recognize as _recognize
from vision.recognize_shop import recognize_image as _recognize_image


def recognize(
    screenshot_path: Path,
    config_path: Path = DEFAULT_CONFIG,
    manifest_path: Path = DEFAULT_MANIFEST,
    match_threshold: float = 0.34,
    margin_threshold: float = 0.055,
    frame_threshold: float | None = None,
) -> dict[str, Any]:
    del frame_threshold
    return _recognize(screenshot_path, config_path, manifest_path, match_threshold, margin_threshold)


def recognize_image(
    screenshot: Image.Image,
    screenshot_label: str = "uploaded-image",
    config_path: Path = DEFAULT_CONFIG,
    manifest_path: Path = DEFAULT_MANIFEST,
    match_threshold: float = 0.34,
    margin_threshold: float = 0.055,
    frame_threshold: float | None = None,
) -> dict[str, Any]:
    del frame_threshold
    return _recognize_image(
        screenshot,
        screenshot_label,
        config_path,
        manifest_path,
        match_threshold,
        margin_threshold,
    )


if __name__ == "__main__":
    raise SystemExit(main())
