"""单元测试：python -m pytest tests -q      （不联网，也不需要 API Key）"""
from __future__ import annotations

import pandas as pd

from src import extract_llm as xl
from src.clean import deidentify, near_duplicate_pairs, normalize_text
from src.evaluate import _prf, drop_borderline, mcnemar, skill_counts, split_skills, to_sets
from src.hybrid_verify import evidence, parse
from src.taxonomy import load_taxonomy, normalize

TAX = load_taxonomy()


def test_taxonomy_is_consistent() -> None:
    ids = [s.id for s in TAX.skills]
    assert len(ids) == len(set(ids)) == 85
    assert all(s.aliases or s.patterns for s in TAX.skills)
    assert all(s.category in TAX.categories for s in TAX.skills)


def test_normalize_folds_width_and_spacing() -> None:
    assert normalize("Ｐｙｔｈｏｎ３") == "python3"                # 全角字母、数字转半角
    assert normalize("ＴＣＰ / ＩＰ") == "tcp/ip"                   # 符号两侧的空白去掉
    assert normalize("熟悉（Ｌｉｎｕｘ）") == "熟悉（linux）"        # 中文标点保持不变
    assert normalize("Python3  编程") == "python3 编程"


def test_regex_respects_word_boundaries() -> None:
    by_id = TAX.by_id
    assert by_id["ids_ips"].matches("熟悉 IDS/IPS 等安全设备")
    assert not by_id["ids_ips"].matches("使用 Eclipse 调试")
    assert by_id["version_control"].matches("熟悉 Git 工作流")
    assert not by_id["version_control"].matches("有数字化转型经验")
    assert "golang" not in TAX.match("熟练掌握 C++/Python/Go/Perl/Shell 至少一门语言")   # "/Go/" 被边界规则排除，词表的已知漏报
    assert "golang" in TAX.match("熟悉 Go 语言开发")


def test_context_rules() -> None:
    assert "monitoring" not in TAX.match("负责安全监控工作")             # 普通词“监控”已从触发词里删掉，只保留带上下文限制的模式
    assert "monitoring" not in TAX.match("建设客户端侧安全监控感知能力")
    assert "monitoring" in TAX.match("使用 Prometheus 监控集群") and "monitoring" in TAX.match("搭建日志监控平台")
    assert "security_compliance" not in TAX.match("有代码审计经验")
    assert "security_compliance" in TAX.match("负责安全审计与合规检查")


def test_normalize_text_strips_markup() -> None:
    assert normalize_text("<p>熟悉&nbsp;Linux</p><br/>了解网络") == "熟悉 Linux\n了解网络"


def test_deidentify_masks_contact_details() -> None:
    text, hits = deidentify("联系张老师：13800138000，邮箱 hr@example.com，微信 abc_123，详见 https://example.com/jobs")
    for secret in ("13800138000", "hr@example.com", "abc_123", "example.com", "张老师"):
        assert secret not in text
    assert hits["手机"] == 1 and hits["邮箱"] == 1 and hits["网址"] == 1 and hits["微信号"] == 1 and hits["联系人"] == 1


def test_near_duplicate_detection() -> None:
    # MinHash-LSH 是概率方法：这里用一对确定能被 16 位签名、4 段分带召回的近似重复做回归测试
    base = ("岗位职责：1.负责网络设备配置与巡检 2.处理网络故障 任职要求：熟悉路由交换协议，具备沟通能力"
            "任职要求：1.计算机网络、通信等相关专业本科及以上学历 2.熟悉路由器、交换机等数通产品的配置与调试"
            " 3.具备良好的沟通表达能力和团队协作精神，能承受一定工作压力")
    similar = base.replace("巡检", "巡修", 1)                      # 只改动一个字
    other = "岗位职责：设计并实现推荐算法 任职要求：熟悉机器学习与 Python" * 4
    pairs = near_duplicate_pairs([base, similar, other])
    assert (0, 1) in pairs and all(2 not in pair for pair in pairs)
    assert near_duplicate_pairs([other, other]) == [(0, 1)]      # 完全相同的文本也必须被找出来


def test_parse_output_tolerates_fences_and_names() -> None:
    content = '```json\n{"岗位类别": "网络工程", "学历要求": "本科", "经验要求": "3-5 年",\n "技能": ["python", "Linux 系统", "not_a_skill"]}\n```'
    parsed = xl.parse_output(content, TAX)
    assert parsed["parse_ok"] and parsed["role"] == "网络工程"
    assert parsed["skills"] == ["linux", "python"] and parsed["invalid_skills"] == ["not_a_skill"]
    assert parsed["exp_class"] == "3-5年" and parsed["education"] == "本科"
    assert xl.normalize_class("education", "专科") == "大专"
    assert xl.normalize_class("exp_class", "有 5 年以上工作经验") == "5年以上"
    assert not xl.parse_output("抱歉，我无法完成这个任务。", TAX)["parse_ok"]


def test_evidence_locates_matches_on_raw_text() -> None:
    text = "岗位职责：1.负责防火墙策略配置\n任职要求：熟悉 Firewall 产品，具有三年相关经验，能够独立完成策略设计\n优势：熟悉各类防火墙"
    snippets = evidence(TAX.by_id["firewall"], text)
    assert len(snippets) == 2                                    # 相距不到 24 个字符的两次命中合并进同一段
    assert "防火墙策略配置" in snippets[0] and "Firewall" in snippets[0] and "各类防火墙" in snippets[1]
    assert evidence(TAX.by_id["python"], "岗位要求：具备良好的沟通能力") == []


def test_hybrid_parse_covers_keep_drop_add() -> None:
    candidates = ["python", "monitoring", "linux", "version_control"]
    # 逐行格式：序号和 id 都认；括号里是理由；没有被排除的候选一律保留
    parsed = parse("保留: 1, linux\n排除: monitoring(安防监控); 4(未提到)\n补充: 数据结构与算法基础, python, network_fundamentals\n", TAX, candidates)
    assert parsed["parse_ok"]
    assert parsed["keep"] == ["python", "linux"] and parsed["drop"] == {"monitoring": "安防监控", "version_control": "未提到"}
    assert parsed["add"] == ["algorithms"] and parsed["uncovered"] == []      # 名称换成 id；已在候选里的不重复补充
    assert parsed["invalid"] == ["network_fundamentals"]
    # 输出被截断：只解析出前面的排除，其余候选保留
    cut = parse("保留: python, linux\n排除: monitoring(安防监控); version_con", TAX, candidates)
    assert cut["parse_ok"] and cut["keep"] == ["python", "linux", "version_control"]
    # 模型仍然输出 JSON 时也能解析；理由里出现的"保留"不会被当成标签
    as_json = parse('{"保留": ["python", "monitoring"], "排除": {"monitoring": "应保留，但属于安防"}, "补充": []}', TAX, candidates)
    assert as_json["keep"] == ["python", "linux", "version_control"] and as_json["drop"] == {"monitoring": "应保留，但属于安防"}
    assert not parse("无法判断。", TAX, candidates)["parse_ok"]


def test_skill_counts_and_prf() -> None:
    gold = {"a": {"skills": {"python", "linux"}, "borderline": []}, "b": {"skills": {"python"}, "borderline": []}}
    pred = {"a": {"skills": {"python", "git"}}, "b": {"skills": {"python"}}}
    assert skill_counts(gold, pred, ["a", "b"]) == (2, 1, 1)
    assert _prf(2, 1, 1) == {"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3}


def test_borderline_pairs_are_removed_from_both_sides() -> None:
    gold = {"a": {"skills": {"python", "itil_itsm"}, "borderline": ["itil_itsm"]}}
    preds = {"system": {"a": {"skills": {"python", "itil_itsm", "git"}}}}
    drop_borderline(gold, preds)
    assert gold["a"]["skills"] == {"python"} and preds["system"]["a"]["skills"] == {"python", "git"}


def test_mcnemar_detects_asymmetry() -> None:
    gold = {f"j{i}": {"skills": {"x"}} for i in range(10)}
    a = {f"j{i}": {"skills": {"x"}} for i in range(10)}
    b = {f"j{i}": {"skills": set()} for i in range(10)}          # A 全对、B 全错
    result = mcnemar(gold, a, b, list(gold))
    assert result["a_only_correct"] == 10 and result["b_only_correct"] == 0 and result["p_value"] < 0.01


def test_to_sets_reads_prediction_table() -> None:
    frame = pd.DataFrame([{"jd_id": "a", "skills": "python;linux", "role": "网络工程", "education": "本科", "exp_class": "未提及"}])
    assert split_skills("python;linux") == {"python", "linux"}
    assert to_sets(frame)["a"]["skills"] == {"python", "linux"}
