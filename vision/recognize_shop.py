"""Recognize S18 18.4 champions in five fixed MuMu shop slots.

The recognizer intentionally stays small and auditable: Pillow + NumPy,
fixed geometry, local artwork templates, normalized cross-correlation, and
explicit rejection for weak or ambiguous matches. Rejected slots remain
unknown so the UI can ask for a manual correction.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "vision/configs/emulator-shop-1920x1092.json"
DEFAULT_MANIFEST = ROOT / "vision/shop_manifest.json"
RESAMPLING = getattr(Image, "Resampling", Image).LANCZOS


@dataclass(frozen=True)
class Template:
    champion_id: str
    name: str
    cost: int
    rgb: np.ndarray
    edge: np.ndarray


def _features(image: Image.Image, size: tuple[int, int] = (96, 60)) -> tuple[np.ndarray, np.ndarray]:
    # The game stretches the source poster into the shop artwork area. Trait
    # badges cover the left side, so the stable right-hand 62% is compared.
    fitted = image.convert("RGB").resize(size, RESAMPLING)
    fitted = fitted.crop((round(size[0] * 0.38), 0, size[0], round(size[1] * 0.92)))
    fitted = ImageEnhance.Contrast(fitted).enhance(1.08)
    rgb = np.asarray(fitted, dtype=np.float32) / 255.0
    gray = np.asarray(fitted.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    return rgb, gray


def _ncc(left: np.ndarray, right: np.ndarray) -> float:
    a = left.reshape(-1).astype(np.float32)
    b = right.reshape(-1).astype(np.float32)
    a -= float(a.mean())
    b -= float(b.mean())
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denominator < 1e-8 else float(np.dot(a, b) / denominator)


def _similarity(slot_rgb: np.ndarray, slot_edge: np.ndarray, template: Template) -> float:
    return 0.72 * _ncc(slot_rgb, template.rgb) + 0.28 * _ncc(slot_edge, template.edge)


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    champions = manifest.get("champions", [])
    if not champions:
        raise ValueError("英雄模板清单为空")
    ids = [str(row["id"]) for row in champions]
    if len(ids) != len(set(ids)):
        raise ValueError("英雄模板清单包含重复 ID")
    return manifest


@lru_cache(maxsize=4)
def _load_templates_cached(manifest_name: str, manifest_mtime_ns: int) -> tuple[Template, ...]:
    del manifest_mtime_ns  # Cache key invalidates when the manifest changes.
    manifest_path = Path(manifest_name)
    manifest = load_manifest(manifest_path)
    templates: list[Template] = []
    for champion in manifest["champions"]:
        path = ROOT / "vision" / champion["template"]
        if not path.exists():
            raise FileNotFoundError(f"缺少模板：{path}")
        with Image.open(path) as image:
            rgb, edge = _features(image)
        templates.append(Template(str(champion["id"]), champion["name"], int(champion["cost"]), rgb, edge))
    return tuple(templates)


def load_templates(manifest_path: Path = DEFAULT_MANIFEST) -> list[Template]:
    resolved = manifest_path.resolve()
    return list(_load_templates_cached(str(resolved), resolved.stat().st_mtime_ns))


def catalog(manifest_path: Path = DEFAULT_MANIFEST) -> list[dict[str, Any]]:
    return [
        {"id": str(row["id"]), "name": row["name"], "cost": int(row["cost"])}
        for row in load_manifest(manifest_path)["champions"]
    ]


def _rejection_reason(similarity: float, margin: float, match_threshold: float, margin_threshold: float) -> str:
    if similarity < match_threshold:
        return "low_similarity"
    if margin < margin_threshold:
        return "ambiguous_match"
    return "match"


def recognize(
    screenshot_path: Path,
    config_path: Path = DEFAULT_CONFIG,
    manifest_path: Path = DEFAULT_MANIFEST,
    match_threshold: float = 0.34,
    margin_threshold: float = 0.055,
) -> dict[str, Any]:
    with Image.open(screenshot_path) as source:
        screenshot = source.convert("RGB")
    return recognize_image(
        screenshot,
        screenshot_label=str(screenshot_path.resolve()),
        config_path=config_path,
        manifest_path=manifest_path,
        match_threshold=match_threshold,
        margin_threshold=margin_threshold,
    )


def recognize_image(
    screenshot: Image.Image,
    screenshot_label: str = "uploaded-image",
    config_path: Path = DEFAULT_CONFIG,
    manifest_path: Path = DEFAULT_MANIFEST,
    match_threshold: float = 0.34,
    margin_threshold: float = 0.055,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = load_manifest(manifest_path)
    templates = load_templates(manifest_path)
    screenshot = screenshot.convert("RGB")
    expected = config["environment"]["game_content_size_px"]
    expected_size = (expected["width"], expected["height"])
    if screenshot.size != expected_size:
        raise ValueError(
            f"截图分辨率应为 {expected_size[0]}x{expected_size[1]}，实际为 {screenshot.width}x{screenshot.height}"
        )

    results = []
    for slot_index, region in enumerate(config["regions"]):
        x, y, width, height = region["rect_xywh"]
        slot = screenshot.crop((x, y, x + width, y + height))
        artwork = slot.crop((6, 5, width - 4, min(126, height)))
        slot_rgb, slot_edge = _features(artwork)
        ranked = sorted(
            ((template, _similarity(slot_rgb, slot_edge, template)) for template in templates),
            key=lambda pair: pair[1],
            reverse=True,
        )
        best_template, best_score = ranked[0]
        runner_up, second_score = ranked[1]
        margin = best_score - second_score
        reason = _rejection_reason(best_score, margin, match_threshold, margin_threshold)
        accepted = reason == "match"
        confidence = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
        results.append(
            {
                "slot_index": slot_index,
                "region": region["id"],
                "kind": "champion",
                "id": best_template.champion_id if accepted else None,
                "name": best_template.name if accepted else "未知",
                "cost": best_template.cost if accepted else None,
                "confidence": round(confidence, 4),
                "accepted": accepted,
                "manual_correction_required": not accepted,
                "reason": reason,
                "diagnostics": {
                    "similarity": round(best_score, 4),
                    "runner_up_margin": round(margin, 4),
                    "runner_up": {
                        "id": runner_up.champion_id,
                        "name": runner_up.name,
                        "cost": runner_up.cost,
                    },
                },
            }
        )

    return {
        "schema_version": 2,
        "mode": "shop_template_match",
        "season": config["season"],
        "version": config["version"],
        "screenshot": screenshot_label,
        "template_count": len(templates),
        "thresholds": {
            "similarity": match_threshold,
            "runner_up_margin": margin_threshold,
        },
        "catalog": catalog(manifest_path),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="识别 MuMu 商店中的 S18 18.4 各费用英雄")
    parser.add_argument("screenshot", type=Path, help="1920x1092 PNG/JPG 截图")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--match-threshold", type=float, default=0.34)
    parser.add_argument("--margin-threshold", type=float, default=0.055)
    args = parser.parse_args()
    output = recognize(
        args.screenshot,
        args.config,
        args.manifest,
        args.match_threshold,
        args.margin_threshold,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
