import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from vision.recognize_shop import catalog, recognize, recognize_image  # noqa: E402


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class ShopRecognitionTests(unittest.TestCase):
    def test_varus_leona_and_two_cost_warwick_are_recognized(self):
        rows = recognize(FIXTURES / "varus-leona.png")["results"]
        self.assertEqual([row["id"] for row in rows], ["1507", "1502", None, "2508", "2508"])
        self.assertEqual([row["cost"] for row in rows], [1, 1, None, 2, 2])
        self.assertTrue(rows[2]["manual_correction_required"])
        self.assertEqual(rows[2]["reason"], "low_similarity")

    def test_veigar_sentry_shen_and_leblanc_are_recognized(self):
        rows = recognize(FIXTURES / "veigar-sentry.png")["results"]
        self.assertEqual([row["id"] for row in rows], ["1512", "1512", "1511", "2503", "2511"])
        self.assertEqual([row["cost"] for row in rows], [1, 1, 1, 2, 2])
        self.assertTrue(all(row["accepted"] for row in rows))

    def test_catalog_covers_every_cost_and_all_74_visual_classes(self):
        rows = catalog()
        self.assertEqual(len(rows), 74)
        self.assertEqual(
            {cost: sum(row["cost"] == cost for row in rows) for cost in range(1, 6)},
            {1: 14, 2: 13, 3: 14, 4: 14, 5: 19},
        )
        self.assertEqual(len({row["id"] for row in rows}), 74)

    def test_template_pipeline_accepts_a_representative_of_every_cost(self):
        config = json.loads(
            (ROOT / "vision/configs/emulator-shop-1920x1092.json").read_text(encoding="utf-8")
        )
        representative_ids = ["1500", "2500", "3500", "4500", "5450"]
        screenshot = Image.new("RGB", (1920, 1092), "black")
        for region, champion_id in zip(config["regions"], representative_ids):
            x, y, width, _ = region["rect_xywh"]
            path = ROOT / f"vision/templates/s18_18_4/shop_jcc_archive/{champion_id}.jpg"
            with Image.open(path) as source:
                artwork = source.convert("RGB").resize((width - 10, 121))
            screenshot.paste(artwork, (x + 6, y + 5))

        rows = recognize_image(screenshot)["results"]
        self.assertEqual([row["id"] for row in rows], representative_ids)
        self.assertEqual([row["cost"] for row in rows], [1, 2, 3, 4, 5])

    def test_low_confidence_image_remains_unknown(self):
        output = recognize_image(Image.new("RGB", (1920, 1092), "black"))
        self.assertTrue(all(not row["accepted"] for row in output["results"]))
        self.assertTrue(all(row["id"] is None for row in output["results"]))
        self.assertTrue(all(row["manual_correction_required"] for row in output["results"]))

    def test_wrong_resolution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "截图分辨率应为"):
            recognize(ROOT / "vision/templates/s18_18_4/shop_jcc_archive/1507.jpg")


if __name__ == "__main__":
    unittest.main()
