import base64
import sys
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.services.vision import recognize_shop_base64, shop_catalog  # noqa: E402


class VisionServiceTest(unittest.TestCase):
    def test_catalog_exposes_all_costs(self):
        payload = shop_catalog()
        self.assertEqual(len(payload["champions"]), 74)
        self.assertEqual({row["cost"] for row in payload["champions"]}, {1, 2, 3, 4, 5})

    def test_schema_v2_keeps_unknown_slots_for_manual_correction(self):
        output = BytesIO()
        Image.new("RGB", (1920, 1092), "black").save(output, format="PNG")
        encoded = base64.b64encode(output.getvalue()).decode("ascii")

        payload = recognize_shop_base64(encoded, "blank.png")

        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["mode"], "shop_template_match")
        self.assertEqual(payload["template_count"], 74)
        self.assertEqual(len(payload["results"]), 5)
        self.assertTrue(all(row["id"] is None for row in payload["results"]))
        self.assertTrue(all(row["manual_correction_required"] for row in payload["results"]))


if __name__ == "__main__":
    unittest.main()
