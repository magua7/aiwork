"""单元测试：python -m unittest discover -s tests（不调用任何接口）。"""
import unittest

import numpy as np
import pandas as pd

from src import evade, evaluate, generate, judge, textutil, workflow
from src.features import feature_names, stylometric


class TextUtilTest(unittest.TestCase):
    def test_to_plain_strips_markdown_and_adds_boundary(self):
        text = "## 标题\n\n1. **在线工具**：上传文件\n- 访问网站\n其次，本地软件。\n"
        plain = textutil.to_plain(text)
        self.assertNotIn("**", plain)
        self.assertNotIn("##", plain)
        self.assertTrue(plain.startswith("标题。在线工具：上传文件。"))
        self.assertTrue(plain.endswith("本地软件。"))

    def test_defend_restores_homoglyphs_and_removes_zero_width(self):
        table = textutil.homoglyph_map()
        self.assertGreater(len(table), 300)
        canon, glyph = next(iter(table.items()))
        attacked = f" test{glyph}abc\u200b中文，" + canon
        defended = textutil.defend(attacked)
        self.assertNotIn("\u200b", defended)
        self.assertIn(canon, defended)
        self.assertIn("，", defended)          # 半角逗号统一成中文标点

    def test_sentences(self):
        self.assertEqual(textutil.sentences("你好。他说“走吧！”然后走了"), ["你好。", "他说“走吧！”", "然后走了"])


class FeaturesTest(unittest.TestCase):
    def test_feature_set_is_stable(self):
        names = feature_names()
        self.assertEqual(len(names), 32)
        self.assertEqual(set(stylometric("测试文本。").keys()), set(names))

    def test_ai_style_scores_higher_on_connectors(self):
        human = "我觉得吧，这事儿真没法说。就是挺烦的。反正我自己是不打算去了，爱咋咋地。"
        ai = "首先，需要明确问题的核心。其次，应当从多个角度进行分析。此外，值得注意的是，该方法在一定程度上提升了效率。总之，综上所述，建议综合考量。"
        h, a = stylometric(human), stylometric(ai)
        self.assertGreater(a["connector_per_100"], h["connector_per_100"])


class EvadeTest(unittest.TestCase):
    def setUp(self):
        self.text = "首先需要明确的是，这个问题的核心在于方法的选择。其次，应当考虑实际的可操作性。此外，还要注意细节的把控。总之，建议综合权衡后再做决定。"

    def test_typo_attack_is_seeded_and_shorter_or_equal(self):
        rng = evade.rng_for("Q00001", "e4_typo")
        a, b = evade.typo_attack(self.text, rng), evade.typo_attack(self.text, evade.rng_for("Q00001", "e4_typo"))
        self.assertEqual(a, b)
        self.assertNotEqual(a, self.text)
        self.assertLessEqual(len(a), len(self.text) + 12)

    def test_homoglyph_attack_changes_codepoints_only(self):
        rng = evade.rng_for("Q00001", "e5_homoglyph")
        attacked = evade.homoglyph_attack(self.text, rng)
        self.assertNotEqual(attacked, self.text)
        self.assertIn("\u200b", attacked)
        cleaned = textutil.defend(attacked)
        self.assertEqual(cleaned, textutil.defend(self.text))

    def test_mix_replaces_fraction_of_sentences(self):
        other = "第一句内容完全不同。第二句内容也不同。第三句内容仍然不同。第四句内容还是不同。"
        mixed = evade.mix(self.text, other, 0.5, evade.rng_for("Q00001", "e7_hybrid50"))
        sents = textutil.sentences(mixed)
        self.assertEqual(len(sents), 4)
        self.assertTrue(any(s in other for s in sents))


class GenerateJudgeTest(unittest.TestCase):
    def test_target_len_rounds_to_fifty(self):
        self.assertEqual(generate.target_len(230), 250)
        self.assertEqual(generate.target_len(10), 100)

    def test_valid_rejects_truncation_and_self_reference(self):
        ok = {"ok": True, "finish_reason": "stop", "content": "这是一段足够长的回答文本，用来测试有效性判断。" * 5}
        self.assertTrue(generate.is_valid(ok))
        self.assertFalse(generate.is_valid({**ok, "finish_reason": "length"}))
        self.assertFalse(generate.is_valid({**ok, "content": ok["content"] + "作为一个AI助手，我……"}))
        self.assertFalse(generate.is_valid({**ok, "content": "太短"}))

    def test_judge_score_parses_first_integer(self):
        self.assertEqual(judge.judge_score({"content": "80"}), 80.0)
        self.assertEqual(judge.judge_score({"content": "概率是 5"}), 5.0)
        self.assertTrue(np.isnan(judge.judge_score({"content": "无法判断"})))


class EvaluateTest(unittest.TestCase):
    def test_rates_and_thresholds(self):
        y = np.array([1, 1, 0, 0])
        s = np.array([2.0, 0.5, 0.4, -1.0])
        r = evaluate.rates(y, s, 0.45)
        self.assertEqual((r["tp"], r["fp"]), (2, 0))
        self.assertAlmostEqual(evaluate.threshold_at_fpr([0.1, 0.2, 0.3, 0.4], 0.25), 0.325)   # 分位数线性插值
        self.assertEqual(evaluate.youden_threshold(y, s), 0.45)          # 两类分开时取间隔中点

    def test_bootstrap_brackets_auroc(self):
        rng = np.random.default_rng(0)
        y = np.tile([1, 0], 50)
        s = rng.normal(y * 2, 1)
        groups = np.repeat(np.arange(50), 2)
        lo, hi = evaluate.bootstrap_auroc(y, s, groups, n=200)
        self.assertTrue(lo < evaluate.auroc(y, s) < hi)


class WorkflowTest(unittest.TestCase):
    def test_posterior_respects_base_rate(self):
        p = 0.9
        low, high = workflow.posterior(p, 0.05), workflow.posterior(p, 0.5)
        self.assertLess(low, high)
        self.assertLess(workflow.posterior(p, 0.05, process="strong"), low)
        self.assertGreater(workflow.posterior(p, 0.05, oral="inconsistent"), low)

    def test_tiers(self):
        self.assertEqual(workflow.tier(0.1, "none")[0], "低")
        self.assertEqual(workflow.tier(0.5, "none")[0], "中")
        self.assertEqual(workflow.tier(0.95, "none")[0], "高")


class DataTest(unittest.TestCase):
    def test_pick_respects_length_window(self):
        from src import data_hc3
        long = "这是一条足够长的回答，" * 20
        self.assertGreaterEqual(len(long), 150)
        self.assertEqual(data_hc3.pick(["短", long]), long)
        self.assertIsNone(data_hc3.pick(["短", "还是不够长"]))


if __name__ == "__main__":
    unittest.main()
