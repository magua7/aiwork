"""目标岗位画像的数据支撑：把语料里与 AI / 大模型安全相关的 JD 挑出来，
和其他安全类岗位对比技能构成、招聘类型、学历与经验要求、城市与薪资。"""
from __future__ import annotations

import argparse

import pandas as pd

from src.analyze import OUT, load_main
from src.extract_llm import ROLES
from src.taxonomy import load_taxonomy

EDU_ORDER = ["不限", "大专", "本科", "硕士", "博士", "未提及"]
EXP_ORDER = ["不限", "应届/在校", "1-3年", "3-5年", "5年以上", "未提及"]


def main() -> None:
    parser = argparse.ArgumentParser(description="目标岗位画像统计")
    parser.add_argument("--main", default="qwen27b_hints")
    parser.add_argument("--skill", default="ai_security", help="用来圈定目标岗位 JD 的技能 id")
    args = parser.parse_args()
    taxonomy = load_taxonomy()
    df = load_main(args.main)
    target = df[df.skill_set.map(lambda xs: args.skill in xs)]
    other = df[(df.scope_family == "网络安全") & ~df.index.isin(target.index)]
    rows = []
    for s in taxonomy.skills:
        a = target.skill_set.map(lambda xs: s.id in xs).mean()
        b = other.skill_set.map(lambda xs: s.id in xs).mean()
        rows.append({"skill": s.id, "name": s.name, "category": s.category, "n_target": int(a * len(target)),
                     "share_target": a, "share_other_security": b, "diff": a - b})
    skills = pd.DataFrame(rows).sort_values("diff", ascending=False)
    skills.to_csv(OUT / "target_role_skills.csv", index=False, encoding="utf-8")
    skills[skills.share_target >= 0.15].sort_values("share_target", ascending=False).to_csv(
        OUT / "target_role_core_skills.csv", index=False, encoding="utf-8")

    def dist(frame, col, order):
        counts = frame[col].fillna("未提及").value_counts()
        return [{"维度": col, "取值": v, "目标岗位": int(counts.get(v, 0)),
                 "目标岗位占比": counts.get(v, 0) / len(frame),
                 "其他安全岗": int(other[col].fillna("未提及").value_counts().get(v, 0)),
                 "其他安全岗占比": other[col].fillna("未提及").value_counts().get(v, 0) / len(other)}
                for v in order]

    overview = pd.DataFrame(
        dist(target, "recruit_type", ["校招", "实习", "社招"]) + dist(target, "education", EDU_ORDER)
        + dist(target, "exp_class", EXP_ORDER) + dist(target, "role", ROLES))
    overview.to_csv(OUT / "target_role_requirements.csv", index=False, encoding="utf-8")
    target[["jd_id", "title", "source", "recruit_type", "role", "city", "education", "exp_class", "salary_text",
            "company_industry"]].assign(skills=target.skill_set.map(lambda xs: "、".join(sorted(xs)))).to_csv(
        OUT / "target_role_jds.csv", index=False, encoding="utf-8")
    summary = {"n_target": len(target), "n_other_security": len(other),
               "recruit_type": target.recruit_type.value_counts().to_dict(),
               "city_top": target.city.fillna("未标注").value_counts().head(6).to_dict(),
               "social_salary_median_k": (target[(target.recruit_type == "社招") & target.salary_min_k.notna()]
                                          .assign(mid=lambda d: (d.salary_min_k + d.salary_max_k) / 2).mid.median()),
               "core_skills": skills[skills.share_target >= 0.15].sort_values("share_target", ascending=False)[["name", "share_target"]].values.tolist()}
    (OUT / "target_role_summary.json").write_text(__import__("json").dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(__import__("json").dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
