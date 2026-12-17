# -*- coding: utf-8 -*-
"""38 套 S18 18.4 阵容库自动一致性核查与人工审核底表生成脚本。"""

import csv
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "s18_18_4"
OUT_DIR = PROJECT_ROOT / "deliverables" / "第8次修订与第9次补全_20261217"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = json.loads((DATA_DIR / "lineups.json").read_text(encoding="utf-8"))
    extra = json.loads((DATA_DIR / "lineups_extra_20261202.json").read_text(encoding="utf-8"))
    champions = {str(c["id"]): c for c in json.loads((DATA_DIR / "champions.json").read_text(encoding="utf-8"))}
    items = {str(i["id"]): i for i in json.loads((DATA_DIR / "items.json").read_text(encoding="utf-8"))}
    traits_path = DATA_DIR / "traits.json"
    traits = {str(t["id"]): t for t in json.loads(traits_path.read_text(encoding="utf-8"))} if traits_path.exists() else {}
    shop_manifest = json.loads((PROJECT_ROOT / "vision" / "shop_manifest.json").read_text(encoding="utf-8-sig"))
    shop_names = {str(c["id"]): c["name"] for c in shop_manifest["champions"]}
    champ_names = {**shop_names, **{cid: c["name"] for cid, c in champions.items()}}

    all_lineups = [(x, "base_10") for x in base] + [(x, "extra_28") for x in extra]
    print(f"Total lineups: {len(all_lineups)} (base={len(base)}, extra={len(extra)})")

    ids_seen = set()
    rows = []
    auto_issues = []
    unmapped_summary = []

    for idx, (l, src_group) in enumerate(all_lineups, 1):
        lid = l["id"]
        lname = l.get("name", "")
        issues = []
        if lid in ids_seen:
            issues.append("duplicate_lineup_id")
        ids_seen.add(lid)

        c_list = l.get("champions", [])
        c_ids = [str(c["champion_id"]) for c in c_list]
        dup_c = [cid for cid, cnt in Counter(c_ids).items() if cnt > 1]
        if dup_c:
            issues.append(f"duplicate_champion_id:{dup_c}")

        core_names = []
        all_c_names = []
        total_item_slots = 0
        for c in c_list:
            cid = str(c["champion_id"])
            cname = champ_names.get(cid)
            if not cname:
                issues.append(f"unknown_champion_id:{cid}")
                cname = f"UNKNOWN({cid})"
            elif cid not in champions:
                issues.append(f"champ_only_in_shop_manifest_not_champions_json:{cid}({cname})")
            all_c_names.append(cname)
            if c.get("is_core"):
                core_names.append(cname)
            for iid in c.get("recommended_item_ids", []):
                total_item_slots += 1
                if str(iid) not in items:
                    issues.append(f"unknown_item_id:{iid}")

        for tid in l.get("traits", []):
            if traits and str(tid) not in traits:
                issues.append(f"unknown_trait:{tid}")

        if not l.get("source_url"):
            issues.append("missing_source_url")
        if l.get("season") != "S18" or str(l.get("version")) != "18.4":
            issues.append(f"version_mismatch:{l.get('season')}/{l.get('version')}")

        unmapped_eq = l.get("unmapped_equipment", [])
        if unmapped_eq:
            unmapped_summary.append({"idx": idx, "id": lid, "name": lname, "unmapped_equipment": unmapped_eq})

        if issues:
            auto_issues.append({"idx": idx, "id": lid, "name": lname, "source": src_group, "issues": issues})

        rows.append({
            "序号": idx,
            "来源批次": src_group,
            "阵容ID": lid,
            "阵容名称": lname,
            "英雄数": len(c_list),
            "核心英雄": "、".join(core_names),
            "全部英雄": "、".join(all_c_names),
            "配装位总数": total_item_slots,
            "未映射装备标注": "；".join(map(str, unmapped_eq)) if unmapped_eq else "",
            "转职/特殊条件": "；".join(map(str, l.get("requirements", []))) if l.get("requirements") else "",
            "verification_status": l.get("verification_status", ""),
            "collected_at": l.get("collected_at", ""),
            "source_url": l.get("source_url", ""),
            "自动规则核查": "PASS" if not issues else " | ".join(issues),
        })

    csv_path = OUT_DIR / "38套阵容自动核查底表.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_lineups": len(all_lineups),
        "base_10_count": len(base),
        "extra_28_count": len(extra),
        "auto_issue_lineup_count": len(auto_issues),
        "auto_issues": auto_issues,
        "unmapped_equipment_lineup_count": len(unmapped_summary),
        "unmapped_equipment_details": unmapped_summary,
        "verification_status_counts": dict(Counter(l.get("verification_status", "") for l, _ in all_lineups)),
        "collected_at_counts": dict(Counter(l.get("collected_at", "") for l, _ in all_lineups)),
    }
    json_path = OUT_DIR / "38套阵容自动核查摘要.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Summary:", json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved CSV:", csv_path)


if __name__ == "__main__":
    main()
