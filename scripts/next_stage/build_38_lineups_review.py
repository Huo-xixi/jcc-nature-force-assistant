# -*- coding: utf-8 -*-
"""生成 38 套 S18 18.4 阵容人工抽查审核页（含来源链接、英雄与装备清单、一键导出审核记录 JSON）。"""

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "deliverables" / "第8次修订与第9次补全_20261217"


def main():
    csv_path = OUT_DIR / "38套阵容自动核查底表.csv"
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    payload = json.dumps(rows, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>38 套 S18 18.4 阵容人工审核记录页</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", sans-serif; margin: 0; background: #f6f8fa; color: #1f2328; }}
  header {{ position: sticky; top: 0; z-index: 20; background: #fff; border-bottom: 1px solid #d0d7de; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  h1 {{ font-size: 16px; margin: 0; color: #1b365d; }}
  .controls {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  button, input {{ font-family: inherit; font-size: 13px; padding: 6px 10px; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; cursor: pointer; }}
  button.primary {{ background: #1b365d; color: #fff; border-color: #1b365d; }}
  .stats {{ background: #fff; margin: 12px 20px; padding: 12px 16px; border: 1px solid #d0d7de; border-radius: 8px; font-size: 13px; display: flex; gap: 24px; flex-wrap: wrap; }}
  table {{ width: calc(100% - 40px); margin: 0 20px 40px; border-collapse: collapse; background: #fff; font-size: 12px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #e8eef5; color: #1b365d; position: sticky; top: 58px; }}
  tr.st-ok {{ background: #f0fff4; }}
  tr.st-err {{ background: #fff5f5; }}
  .btn-ok.on {{ background: #1a7f37; color: #fff; border-color: #1a7f37; }}
  .btn-err.on {{ background: #cf222e; color: #fff; border-color: #cf222e; }}
</style>
</head>
<body>
<header>
  <h1>38 套 S18 18.4 阵容库人工审核记录页</h1>
  <div class="controls">
    审核人：<input id="reviewer" type="text" value="潘熠" style="width:90px"/>
    <button onclick="markAllUncheckedOk()">其余批量标无误（仅在确认逐条看过后点）</button>
    <button class="primary" onclick="exportAudit()">导出审核记录 JSON</button>
  </div>
</header>
<div class="stats" id="stats"></div>
<table>
  <thead>
    <tr>
      <th style="width:45px">#</th>
      <th style="width:85px">批次</th>
      <th style="width:120px">阵容名称</th>
      <th style="width:220px">核心与全部英雄</th>
      <th style="width:160px">未映射装备 / 特殊条件</th>
      <th style="width:140px">来源链接</th>
      <th style="width:160px">人工核对</th>
      <th>错误说明 / 备注</th>
    </tr>
  </thead>
  <tbody id="tbody"></tbody>
</table>
<script>
const ROWS = {payload};
const STORE_KEY = "lineups_38_human_audit_v1";
let state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");

function save() {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }}
function setSt(id, st) {{
  if (!state[id]) state[id] = {{ status: null, note: "" }};
  state[id].status = (state[id].status === st) ? null : st;
  save(); render();
}}
function setNote(id, val) {{
  if (!state[id]) state[id] = {{ status: null, note: "" }};
  state[id].note = val;
  save();
}}
function markAllUncheckedOk() {{
  if (!confirm("请确认你已逐条目视核对未标记项，再执行批量标记。")) return;
  for (const r of ROWS) {{
    if (!state[r["阵容ID"]]?.status) state[r["阵容ID"]] = {{ status: "ok", note: state[r["阵容ID"]]?.note || "" }};
  }}
  save(); render();
}}

function render() {{
  let checked = 0, ok = 0, err = 0;
  for (const r of ROWS) {{
    const s = state[r["阵容ID"]]?.status;
    if (s) checked++;
    if (s === "ok") ok++;
    if (s === "err") err++;
  }}
  document.getElementById("stats").innerHTML = `
    <span>总计：<b>${{ROWS.length}}</b> 套（原 10 套 + 新增 28 套）</span>
    <span>已抽查/核对：<b>${{checked}}</b> 条</span>
    <span style="color:#1a7f37">核对无误：<b>${{ok}}</b> 条</span>
    <span style="color:#cf222e">发现错误：<b>${{err}}</b> 条</span>
  `;
  document.getElementById("tbody").innerHTML = ROWS.map(r => {{
    const id = r["阵容ID"];
    const cur = state[id] || {{ status: null, note: "" }};
    const trCls = cur.status ? "st-" + cur.status : "";
    return `
      <tr class="${{trCls}}">
        <td>${{r["序号"]}}</td>
        <td>${{r["来源批次"]}}</td>
        <td><b>${{r["阵容名称"]}}</b><br/><span style="color:#57606a">${{id}}</span></td>
        <td><b>核心</b>：${{r["核心英雄"]}}<br/><b>全部(${{r["英雄数"]}})</b>：${{r["全部英雄"]}}</td>
        <td>${{r["未映射装备标注"] ? "未映射：" + r["未映射装备标注"] : "无未映射装备"}}${{r["转职/特殊条件"] ? "<br/>条件：" + r["转职/特殊条件"] : ""}}</td>
        <td><a href="${{r["source_url"]}}" target="_blank">${{r["source_url"]}}</a></td>
        <td>
          <button class="btn-ok ${{cur.status==='ok'?'on':''}}" onclick="setSt('${{id}}','ok')">✓ 无误</button>
          <button class="btn-err ${{cur.status==='err'?'on':''}}" onclick="setSt('${{id}}','err')">✗ 有错</button>
        </td>
        <td><input style="width:100%" value="${{(cur.note||'').replace(/"/g,'&quot;')}}" onchange="setNote('${{id}}', this.value)" placeholder="若发现错误请写清具体字段"/></td>
      </tr>
    `;
  }}).join("");
}}

function exportAudit() {{
  const reviewer = document.getElementById("reviewer").value.trim() || "未填写";
  let checked = 0, ok = 0, err = 0;
  const errorDetails = [];
  for (const r of ROWS) {{
    const cur = state[r["阵容ID"]];
    if (cur?.status) checked++;
    if (cur?.status === "ok") ok++;
    if (cur?.status === "err") {{
      err++;
      errorDetails.push({{ id: r["阵容ID"], name: r["阵容名称"], note: cur.note || "" }});
    }}
  }}
  const report = {{
    exported_at: new Date().toISOString(),
    reviewer,
    total_lineups: ROWS.length,
    sampled_checked_count: checked,
    ok_count: ok,
    error_count: err,
    error_details: errorDetails,
    per_lineup: state
  }};
  const blob = new Blob([JSON.stringify(report, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "38套阵容人工审核记录.json";
  a.click();
}}

render();
</script>
</body>
</html>
"""
    out_html = OUT_DIR / "38套阵容人工审核页.html"
    out_html.write_text(html, encoding="utf-8")
    print("Saved HTML:", out_html)


if __name__ == "__main__":
    main()
