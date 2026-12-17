# -*- coding: utf-8 -*-
"""生成第 16 段准备阶段 40 帧「商店 + 装备」两路人工真值核对页（裁剪实图 + 一键导出平账 JSON）。"""

import base64
import io
import json
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V16_ROOT = PROJECT_ROOT / "artifacts" / "blind_video16_20261214"
OUT_DIR = PROJECT_ROOT / "deliverables" / "第8次修订与第9次补全_20261217"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def crop_b64(img: Image.Image, box, max_w=240, pad=4) -> str:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img.width, x2 + pad)
    y2 = min(img.height, y2 + pad)
    c = img.crop((x1, y1, x2, y2))
    if c.width > max_w:
        ratio = max_w / c.width
        c = c.resize((max_w, max(1, int(round(c.height * ratio)))), Image.LANCZOS)
    elif c.width < 96:
        scale = 96 / max(1, c.width)
        c = c.resize((96, max(1, int(round(c.height * scale)))), Image.NEAREST)
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    prep = json.loads((V16_ROOT / "independent_annotation/exports/video16_prep_annotations_20261214.json").read_text(encoding="utf-8"))
    bundle = json.loads((V16_ROOT / "offline_replay_v3/replay_bundle.json").read_text(encoding="utf-8"))

    prep_set = {f["sample_frame"]: f for f in prep["frames"] if f.get("scene") == "preparation"}
    shop_items = []
    eq_items = []

    for fr in bundle["frames"]:
        sf = fr["sample_frame"]
        if sf not in prep_set:
            continue
        img_path = V16_ROOT / "frames" / fr["file"]
        gate_triggered = bool(fr["phase_gate"].get("is_preparation"))
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            # Shop (raw v2 evaluated on all 40 GT prep frames; also track if v3 gate triggered)
            v2_shop = fr["v2"].get("shop", {}).get("results", [])
            v3_shop_map = {r["slot_index"]: r for r in fr["v3"].get("shop", {}).get("results", [])}
            for r in v2_shop:
                sidx = r["slot_index"]
                v3_r = v3_shop_map.get(sidx, {})
                v3_acc = bool(gate_triggered and v3_r.get("accepted"))
                shop_items.append({
                    "id": f"shop_f{sf:03d}_s{sidx}",
                    "sample_frame": sf,
                    "time": fr["time"],
                    "file": fr["file"],
                    "gate_triggered": gate_triggered,
                    "slot_index": sidx,
                    "hero_name": r.get("hero_name") or "unknown",
                    "accepted_v2": bool(r.get("accepted")),
                    "accepted_v3_gated": v3_acc,
                    "inliers": r.get("inliers", 0),
                    "similarity": round(float(r.get("similarity", 0.0)), 4),
                    "img": crop_b64(rgb, r["xyxy"], max_w=220, pad=2),
                })

            # Equipment (raw v2 gold-border slots on all 40 GT prep frames)
            v2_eq = fr["v2"].get("equipment", [])
            for ei, r in enumerate(v2_eq):
                eq_items.append({
                    "id": f"eq_f{sf:03d}_{ei:02d}",
                    "sample_frame": sf,
                    "time": fr["time"],
                    "file": fr["file"],
                    "gate_triggered": gate_triggered,
                    "slot": r.get("slot", ""),
                    "name": r.get("name") or "unknown",
                    "accepted_v2": bool(r.get("accepted")),
                    "accepted_v3_gated": bool(gate_triggered and r.get("accepted")),
                    "consumable": bool(r.get("consumable")),
                    "score": round(float(r.get("score", 0.0)), 4),
                    "margin": round(float(r.get("margin", 0.0)), 4),
                    "img": crop_b64(rgb, r["xyxy"], max_w=112, pad=8),
                })

    summary_meta = {
        "video": "金铲铲之战(16).mp4",
        "prep_frames": len(prep_set),
        "shop_total_slots": len(shop_items),
        "shop_v2_accepted": sum(1 for x in shop_items if x["accepted_v2"]),
        "shop_v3_gated_accepted": sum(1 for x in shop_items if x["accepted_v3_gated"]),
        "eq_total_slots": len(eq_items),
        "eq_v2_accepted": sum(1 for x in eq_items if x["accepted_v2"]),
        "eq_v3_gated_accepted": sum(1 for x in eq_items if x["accepted_v3_gated"]),
    }
    print("Generated review items:", json.dumps(summary_meta, ensure_ascii=False))

    payload_json = json.dumps({"meta": summary_meta, "shop": shop_items, "equipment": eq_items}, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>第16段准备阶段（40帧）商店与装备人工真值核对页</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", sans-serif; margin: 0; background: #f6f8fa; color: #1f2328; }}
  header {{ position: sticky; top: 0; z-index: 20; background: #fff; border-bottom: 1px solid #d0d7de; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  h1 {{ font-size: 16px; margin: 0; color: #1b365d; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button, select, input {{ font-family: inherit; font-size: 13px; padding: 6px 10px; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; cursor: pointer; }}
  button.primary {{ background: #1b365d; color: #fff; border-color: #1b365d; }}
  button.tab.active {{ background: #1b365d; color: #fff; border-color: #1b365d; }}
  .stats {{ background: #fff; margin: 12px 20px; padding: 12px 16px; border: 1px solid #d0d7de; border-radius: 8px; display: flex; flex-wrap: wrap; gap: 20px; font-size: 13px; }}
  .stat-box b {{ font-size: 15px; color: #1b365d; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; padding: 0 20px 40px; }}
  .card {{ background: #fff; border: 2px solid #d0d7de; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }}
  .card.st-correct {{ border-color: #1a7f37; background: #f0fff4; }}
  .card.st-wrong {{ border-color: #cf222e; background: #fff5f5; }}
  .card.st-empty {{ border-color: #9a6700; background: #fffbeb; }}
  .card img {{ width: 100%; height: 120px; object-fit: contain; background: #111; border-radius: 4px; }}
  .meta {{ font-size: 12px; color: #57606a; display: flex; justify-content: space-between; }}
  .pred {{ font-size: 15px; font-weight: bold; color: #1f2328; }}
  .badge {{ font-size: 11px; padding: 2px 6px; border-radius: 4px; background: #eaeef2; }}
  .badge.acc {{ background: #dafbe1; color: #116329; }}
  .badge.rej {{ background: #fff8c5; color: #7d4e00; }}
  .btns {{ display: flex; gap: 6px; }}
  .btns button {{ flex: 1; padding: 6px 4px; font-size: 12px; }}
  .btns button.on-correct {{ background: #1a7f37; color: #fff; border-color: #1a7f37; }}
  .btns button.on-wrong {{ background: #cf222e; color: #fff; border-color: #cf222e; }}
  .btns button.on-empty {{ background: #9a6700; color: #fff; border-color: #9a6700; }}
  .note-in {{ width: 100%; font-size: 12px; padding: 4px 6px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>第16段独立盲测（40准备帧）商店与装备人工真值核对</h1>
  </div>
  <div class="controls">
    <button class="tab active" id="tab-shop" onclick="switchTab('shop')">商店路</button>
    <button class="tab" id="tab-eq" onclick="switchTab('equipment')">装备路</button>
    <select id="filterMode" onchange="render()">
      <option value="accepted_v2" selected>仅看有输出 (accepted)</option>
      <option value="all">查看全量槽位（含拒识/空槽）</option>
      <option value="unlabeled">仅看未核对</option>
    </select>
    <input id="reviewer" type="text" value="潘熠" placeholder="审核人" style="width:80px"/>
    <button class="primary" onclick="exportReport()">导出真值统计 JSON</button>
  </div>
</header>

<div class="stats" id="statsBar"></div>
<div class="grid" id="grid"></div>

<script>
const DATA = {payload_json};
const STORE_KEY = "v16_shop_eq_human_audit_v1";
let state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let currentTab = "shop";

function saveState() {{
  localStorage.setItem(STORE_KEY, JSON.stringify(state));
}}

function switchTab(tab) {{
  currentTab = tab;
  document.getElementById("tab-shop").classList.toggle("active", tab === "shop");
  document.getElementById("tab-eq").classList.toggle("active", tab === "equipment");
  render();
}}

function setStatus(id, val) {{
  if (!state[id]) state[id] = {{ status: null, note: "" }};
  state[id].status = (state[id].status === val) ? null : val;
  saveState();
  render();
}}

function setNote(id, val) {{
  if (!state[id]) state[id] = {{ status: null, note: "" }};
  state[id].note = val;
  saveState();
}}

function calcStats(items) {{
  const accV2 = items.filter(x => x.accepted_v2);
  const accV3 = items.filter(x => x.accepted_v3_gated);
  const count = (arr) => {{
    let labeled = 0, correct = 0, wrong = 0, empty = 0;
    for (const x of arr) {{
      const s = state[x.id]?.status;
      if (s) labeled++;
      if (s === "correct") correct++;
      if (s === "wrong") wrong++;
      if (s === "empty") empty++;
    }}
    return {{ total: arr.length, labeled, correct, wrong, empty }};
  }};
  return {{ all: count(items), v2_acc: count(accV2), v3_acc: count(accV3) }};
}}

function render() {{
  const items = DATA[currentTab];
  const mode = document.getElementById("filterMode").value;
  const st = calcStats(items);
  const sShop = calcStats(DATA.shop);
  const sEq = calcStats(DATA.equipment);

  document.getElementById("statsBar").innerHTML = `
    <div class="stat-box"><b>商店 v2 输出 (${{sShop.v2_acc.total}}条)</b>：已核 ${{sShop.v2_acc.labeled}} ｜ 正确 ${{sShop.v2_acc.correct}} ｜ 误报 ${{sShop.v2_acc.wrong + sShop.v2_acc.empty}}</div>
    <div class="stat-box"><b>商店 v3 门控 (${{sShop.v3_acc.total}}条)</b>：已核 ${{sShop.v3_acc.labeled}} ｜ 正确 ${{sShop.v3_acc.correct}} ｜ 误报 ${{sShop.v3_acc.wrong + sShop.v3_acc.empty}}</div>
    <div class="stat-box"><b>装备 v2 输出 (${{sEq.v2_acc.total}}条)</b>：已核 ${{sEq.v2_acc.labeled}} ｜ 正确 ${{sEq.v2_acc.correct}} ｜ 误报 ${{sEq.v2_acc.wrong + sEq.v2_acc.empty}}</div>
    <div class="stat-box"><b>装备 v3 门控 (${{sEq.v3_acc.total}}条)</b>：已核 ${{sEq.v3_acc.labeled}} ｜ 正确 ${{sEq.v3_acc.correct}} ｜ 误报 ${{sEq.v3_acc.wrong + sEq.v3_acc.empty}}</div>
  `;

  const shown = items.filter(x => {{
    if (mode === "accepted_v2") return x.accepted_v2;
    if (mode === "unlabeled") return x.accepted_v2 && !state[x.id]?.status;
    return true;
  }});

  const grid = document.getElementById("grid");
  grid.innerHTML = shown.map(x => {{
    const cur = state[x.id] || {{ status: null, note: "" }};
    const cls = cur.status ? "st-" + cur.status : "";
    const predText = currentTab === "shop" ? x.hero_name : (x.name + (x.consumable ? " [消耗品]" : ""));
    const infoText = currentTab === "shop"
      ? `槽位${{x.slot_index+1}} · inliers=${{x.inliers}}`
      : `score=${{x.score}} · m=${{x.margin}}`;
    const btn3Label = currentTab === "shop" ? "空槽/遮挡(误报)" : "非装备框(误报)";
    return `
      <div class="card ${{cls}}">
        <div class="meta">
          <span>#${{x.sample_frame}} (${{x.time}}s) ${{x.gate_triggered ? "🟢门控" : ""}}</span>
          <span class="badge ${{x.accepted_v2 ? "acc" : "rej"}}">${{x.accepted_v2 ? "输出" : "拒识"}}</span>
        </div>
        <img src="${{x.img}}" alt="${{x.id}}"/>
        <div class="pred">${{predText}}</div>
        <div class="meta"><span>${{infoText}}</span><span>${{x.file}}</span></div>
        <div class="btns">
          <button class="${{cur.status==='correct'?'on-correct':''}}" onclick="setStatus('${{x.id}}','correct')">✓ 正确</button>
          <button class="${{cur.status==='wrong'?'on-wrong':''}}" onclick="setStatus('${{x.id}}','wrong')">✗ 错名误报</button>
          <button class="${{cur.status==='empty'?'on-empty':''}}" onclick="setStatus('${{x.id}}','empty')">${{btn3Label}}</button>
        </div>
        <input class="note-in" placeholder="备注（如真实名字）" value="${{(cur.note||'').replace(/"/g,'&quot;')}}" onchange="setNote('${{x.id}}', this.value)"/>
      </div>
    `;
  }}).join("");
}}

function exportReport() {{
  const reviewer = document.getElementById("reviewer").value.trim() || "未填写";
  const sShop = calcStats(DATA.shop);
  const sEq = calcStats(DATA.equipment);
  const payload = {{
    exported_at: new Date().toISOString(),
    reviewer,
    video: DATA.meta.video,
    prep_frames: DATA.meta.prep_frames,
    summary: {{
      shop_v2_40prep: sShop.v2_acc,
      shop_v3_28gated: sShop.v3_acc,
      equipment_v2_40prep: sEq.v2_acc,
      equipment_v3_28gated: sEq.v3_acc,
    }},
    annotations: state
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "video16_shop_equipment_human_audit.json";
  a.click();
}}

render();
</script>
</body>
</html>
"""
    out_html = OUT_DIR / "第16段商店与装备真值核对页.html"
    out_html.write_text(html, encoding="utf-8")
    print("Saved HTML:", out_html)


if __name__ == "__main__":
    main()
