import json
import unittest
from PIL import Image
from .core import Equipment, PROJECT


class EquipmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher=Equipment()
        cls.grid=json.loads((PROJECT/'vision/live/profile.json').read_text(encoding='utf-8'))['equipment']

    def test_real_frame_and_shifted_inventory(self):
        path=PROJECT/'artifacts/capture11_direct_20261124_v4/runs/20261124T090505Z_c64a7706/source.png'
        with Image.open(path) as source: image=source.convert('RGB')
        for dx,dy in [(0,0),(9,18)]:
            shifted=Image.new('RGB',image.size);shifted.paste(image,(dx,dy))
            rows=self.matcher.recognize(shifted,self.grid)
            self.assertEqual(len(rows),3)
            self.assertTrue(any(r['name']=='暴风之剑' and r['accepted'] for r in rows))
            self.assertTrue(any(r['name']=='拆卸器' and r['consumable'] for r in rows))
            self.assertTrue(any(not r['accepted'] for r in rows))

    def test_empty_frame_has_no_items(self):
        self.assertEqual(self.matcher.recognize(Image.new('RGB',(1920,1080)),self.grid),[])


if __name__=='__main__':unittest.main()
