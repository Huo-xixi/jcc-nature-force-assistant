"""Create a compact, real-image showcase for a report."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


def main():
    p = argparse.ArgumentParser(); p.add_argument("--results", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(); payload = json.loads(args.results.read_text(encoding="utf-8")); root = args.results.parent
    rows=[]
    for frame in payload["frames"]:
        for rec in frame["records"]:
            if rec.get("accepted") and float(rec.get("score",0)) >= 0.88:
                rows.append(dict(rec, frame=frame["name"], crop_path=root / rec["crop"]))
    by=defaultdict(list)
    for r in rows: by[r["hero_name"]].append(r)
    chosen=[]
    for hero, part in sorted(by.items()):
        part.sort(key=lambda x: float(x.get("score",0)), reverse=True)
        chosen.append(part[0])
    chosen=chosen[:18]
    font_path="C:/Windows/Fonts/msyh.ttc"; font=ImageFont.truetype(font_path,20); small=ImageFont.truetype(font_path,16)
    cols=6; cell_w=230; cell_h=245; rows_n=(len(chosen)+cols-1)//cols
    sheet=Image.new("RGB",(cols*cell_w,rows_n*cell_h),(255,255,255)); draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(chosen):
        try:
            with Image.open(r["crop_path"]) as im: tile=ImageOps.contain(im.convert("RGB"),(214,185))
        except Exception: continue
        x=(i%cols)*cell_w; y=(i//cols)*cell_h
        sheet.paste(tile,(x+(cell_w-tile.width)//2,y+5))
        draw.text((x+8,y+195),f"{r['hero_name']}  {float(r['score']):.3f}",font=font,fill=(0,0,0))
        draw.text((x+8,y+222),f"{r['frame']} #{r['number']}",font=small,fill=(60,60,60))
    args.output.parent.mkdir(parents=True,exist_ok=True); sheet.save(args.output,quality=95)
    print(json.dumps({"selected":len(chosen),"source_rows":len(rows),"output":str(args.output)},ensure_ascii=False),flush=True)


if __name__ == "__main__": main()
