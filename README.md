# 大模型时代网络工程 / 网络安全就业分析、岗位画像与学习路径设计

《开源人工智能》课程大作业（题目 1）：从公开招聘 JD 中抽取岗位类别、学历、经验和技能，评估开源大模型与正则基线，
做技能统计与聚类，据此选择目标岗位并设计学习路径。报告见 [`report/main.pdf`](report/main.pdf)。

> 本仓库还包含题目 2：《面向 AI 写作场景“去 AI 味”：文本 AI 检测、去 AI 特征攻防研究》，在子目录
> [`topic2-ai-text-detection/`](topic2-ai-text-detection/)，报告与复现说明见其中的 README。
>
> 题目 3：《基于开源大模型构建贴合个人口味、高性价比的家乡美食地图（河南开封）》在子目录
> [`topic3-kaifeng-food-map/`](topic3-kaifeng-food-map/)，报告与地图见其中的 README 与 `figures/`。

## 先说三件事（如实说明）

1. **模型是开源的，但不是本地部署的。** 实验通过 OpenAI 兼容接口调用硅基流动上的开源模型
   `Qwen/Qwen3.5-27B` 和 `Qwen/Qwen3.5-9B`，没有下载模型权重。代码只依赖 OpenAI 兼容接口，
   把 `--base-url` 指向本地 llama.cpp 的 `llama-server` 即可换成真正的本地部署。
2. **标注集的初稿和逐对复核都由 AI 助手完成**（规范见 [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md)），
   没有经过独立的人工逐条复核。复核清单和每一条判定的理由都公开在 `data/annotations/` 里，可以用
   `python -m src.adjudicate jd JD0001` 逐条复查。
3. **所有数字都可以离线复现。** 每次模型请求的原始返回都保存在 `data/outputs/llm_raw/`，
   不联网、不需要 Key 就能重新算出全部指标、表格和图。

## 结果速览（测试集 117 条 JD，按“（JD，技能）对”计分）

| 抽取方案 | 精确率 | 召回率 | F1 |
|---|---|---|---|
| 正则基线 | 84.7% | 90.1% | 87.3% |
| Qwen3.5-9B，单次抽取 | 82.1% | 57.4% | 67.6% |
| **Qwen3.5-9B，规则召回 + 逐项判定（不补充）** | **90.8%** | **83.2%** | **86.9%** |
| Qwen3.5-27B，单次抽取（主实验） | 94.2% | 79.8% | 86.4% |
| **Qwen3.5-27B，规则召回 + 逐项判定（不补充）** | **97.0%** | **87.3%** | **91.9%** |
| 正则 ∪ 27B 单次抽取 | 82.3% | 96.6% | 88.8% |

- 单次抽取：大模型比正则“更准但不全”，两者 F1 没有显著差异；岗位类别分类必须用模型（27B 准确率 88.9%，正则 65.0%）。
- 针对“优先开源小模型”的要求：9B 模型独立抽取很差（F1 67.6%），但只让它对正则给出的候选做是非判断，
  F1 升到 86.9%，与 27B 单次抽取持平；同样的拆分用在 27B 上得到全部方案里最高的 91.9%。
- 让模型从词表里“自由补充”漏掉的技能会引入大量误抽，不可取。
- 全部模型调用合计约 4.6 元（按平台价格估算）。

## 目录结构

```
config/                   技能词表 skill_taxonomy.json、采集清单、人工剔除清单
src/
  crawl/                  采集器（robots.txt、限速、断点续跑）：nowcoder.py、tencent.py
  clean.py                清洗：规范化、脱敏、去重、相关性筛选
  lexicon.py              相关性判定用的词表与规则
  taxonomy.py             技能词表加载与正则匹配
  extract_regex.py        正则基线
  extract_llm.py          开源模型单次抽取（OpenAI 兼容接口）
  hybrid_verify.py        规则召回候选 + 模型逐项判定
  annotate.py             标注集抽样与标注辅助
  adjudicate.py           逐对复核：生成复核清单、查看、应用判定
  evaluate.py             评估：P/R/F1、自助法置信区间、McNemar 检验
  error_analysis.py       误差案例与原因分类
  analyze.py              技能统计、共现网络与社区发现、K-Means、AI 相关表述
  role_profile.py         目标岗位画像统计
  visualize.py            全部图表
  report_tables.py        由实验输出生成 LaTeX 表格和正文数字宏
  report_appendix.py      附录长表与提示词清单
data/
  raw/                    采集到的原始记录与采集清单（manifest）
  processed/              jd_clean.csv（最终数据集）、被剔除记录及原因
  annotations/            标注集、金标准 gold.jsonl、复核清单与判定记录
  outputs/                各系统预测、评估指标、统计结果、模型原始返回（llm_raw/）
docs/annotation_guidelines.md   标注规范 v1.1
figures/                  图表（PDF + PNG）
report/                   LaTeX 报告：main.tex、sec1–7.tex、refs.bib、main.pdf
research/verify_refs.py   参考文献逐条机核（Crossref / arXiv / GitHub / 国家标准全文公开系统）
tests/test_pipeline.py    单元测试
run_all.py                一键复现
```

## 安装

Python 3.10 及以上：

```bash
pip install -r requirements.txt
```

报告用 [Tectonic](https://tectonic-typesetting.github.io/) 或 XeLaTeX 编译：

```bash
cd report && tectonic main.tex      # 生成 report/main.pdf
```

## 复现

```bash
python run_all.py                   # 离线：清洗 → 正则 → 重新解析已保存的模型返回 → 评估 → 统计 → 图表 → 表格
python run_all.py --from evaluate   # 从某一步开始
python -m pytest tests -q           # 单元测试
python report/qa_layout.py          # 编译后的版面自检（溢出、大面积空白）
```

重新调用模型（会覆盖 `data/outputs/` 下的模型结果）需要先在项目根目录的 `.env` 里写入：

```
SILICONFLOW_API_KEY=你的Key
SILICONFLOW_MODEL=Qwen/Qwen3.5-27B
```

然后运行 `python run_all.py --llm`。**`.env` 已被 `.gitignore` 排除，不要提交 Key。**

指向本地 llama.cpp：

```bash
python -m src.extract_llm --run-tag local --base-url http://127.0.0.1:8080/v1 --no-enable-thinking-param
```

## 数据

- 来源：牛客网职位广场（校招 / 实习 / 社招）和腾讯招聘官网（社招）。采集前读取 robots.txt，同站点请求间隔随机 3–6 秒，
  User-Agent 为 `JD-Skill-ResearchBot/1.0`，每个任务最多 10 页，遇到 403 或验证码立即停止；没有绕过登录、验证码或签名。
- 流程：1738 条原始记录 → 精确去重 1084 条 → MinHash 近似去重 951 条 → 规则判定相关 228 条 →
  逐条复核剔除 18 条 → **最终语料 210 条**（牛客 155、腾讯 55）。
- 脱敏：手机、座机、邮箱、微信号、QQ、身份证号、网址在落盘前替换为占位符；公司名替换为稳定化名。
  本语料中脱敏规则命中 0 条。
- 字段说明见 `data/processed/jd_clean.csv` 与报告附录 E。数据仅用于课程研究，JD 版权归原发布者所有。

## 标注集

从 210 条语料中分层随机抽取 120 条作为测试集（种子 42），剔除 3 条不符合范围的 JD 后为 117 条；另抽 6 条作开发集。
第一轮标注 1457 个技能对；评估发现标注噪声后，对三方不一致的 898 对全部复核，并随机抽 84 对三方一致的对做质检，
得到 1167 个金标准技能对和 307 个“边界”对（评估时对所有系统同时剔除）。

## 许可

代码以 MIT 许可发布（见 `LICENSE`）。
