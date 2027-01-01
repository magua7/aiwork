# 面向 AI 写作场景“去 AI 味”：文本 AI 检测、去 AI 特征攻防研究

《开源人工智能》课程大作业（题目 2）。陈陆洋，长沙理工大学 计算机与通信工程学院 网安2401班，学号 202408060105。

托管地址：<https://github.com/magua7/aiwork/tree/main/topic2-ai-text-detection>（题目 1 在仓库根目录，题目 2 在该子目录）。

本目录包含：实验脚本（`src/`）、对照测试数据（`data/`，含每次模型请求的原始返回）、对比图表（`figures/`）、
风险与伦理分析报告（`report/main.pdf`，根目录下的《去AI味_文本AI检测与去AI特征攻防研究_报告.pdf》是同一文件的副本；源码 `report/*.tex`）、机核参考文献（`report/refs.bib`）与复现入口（`run_all.py`）。

## 做了什么

1. **测试样本（配对设计）**：HC3 中文版里同一道题的人类回答，与开源模型 Qwen3.6-35B-A3B（主）、Qwen3.5-9B、GLM-Z1-9B 以及 HC3 自带的 ChatGPT（2023）回答配对；
   篇幅对齐同一题的人类回答，避免长度混杂。按题目划分为 test 220 / dev 121 / train 401，其余题目只提供人类回答。
2. **检测器（全部在仓库内实现）**：零样本的困惑度、突发性、Binoculars（打分模型是在人类回答上自训练的字符级小模型 MiniZH）；
   监督式的字符 n-gram + SVM、32 项风格特征 + 逻辑回归、bge-m3 句向量 + 逻辑回归；LLM 判别；DNA-GPT 式重生成比对；
   以及 Kirchenbauer 绿名单水印（在 MiniZH 上生成与检测）。
3. **“去 AI 味”规避对照实验**：通用同义改写、“去 AI 味”提示词改写（两个改写模型）、风格迁移、模拟人工笔误、
   同形字 + 零宽字符、回译、人机混合，对每个检测器记录检出率、分数位移、语义相似度和长度变化；并验证检测端的 Unicode 预处理能否化解隐形扰动。
4. **缺陷分析、工具与流程**：误报 / 漏报 / 易被绕过的实证分析，基础率谬误的定量计算；
   面向写作者的“AI 痕迹诊断 + 改写建议 + 可披露改写记录”工具原型（`src/tool`）；
   教师端多模态研判流程（`src/workflow.py`），只输出风险等级与下一步取证建议，不输出“是否作弊”的结论。

## 如实说明

- 所有模型调用都通过硅基流动的 OpenAI 兼容接口完成，不是本地部署；Key 只在 `.env`（已加入 `.gitignore`）。
  用量与费用由 `python -m src.usage` 从原始请求记录汇总（见报告表）。
- 本机没有显卡，未下载任何预训练模型权重；困惑度类检测器与水印实验用的是自训练的约 237 万参数小模型，
  结果只能说明机制，不代表大模型上的效果（报告里已注明）。
- 实验脚本、报告起草由 AI 助手完成，数据与图表均由脚本从原始输出生成，可按下文步骤复现。
- 自查时发现 n-gram 分类器把“句号后加空格”这类排版习惯当成了最强特征，于是把纯文本规范化改成去掉与汉字相邻的空格，
  并对全部离线步骤（打分、评估、图表、表格）重跑了一遍；LLM 判别器的分数需要付费接口，没有重算（输入只差空格），沿用规范化之前的调用结果。

## 目录

```
src/data_hc3.py      下载并整理 HC3 中文配对语料，划分 train/dev/test/pool
src/generate.py      用开源模型生成 AI 文本样本（断点续跑，原始返回落盘）
src/evade.py         “去 AI 味”规避手段（模型改写 + 本地规则扰动）
src/texts.py         汇总所有待测文本为 data/outputs/texts.csv
src/detectors.py     监督式检测器与 bge-m3 向量缓存
src/score.py         训练监督式检测器并给全部文本打分
src/lm_scores.py     困惑度 / 突发性 / Binoculars
src/judge.py         LLM 判别与 DNA-GPT 式重生成比对
src/train_lm.py      训练 MiniZH 字符级小模型
src/watermark.py     绿名单水印生成、检测与扰动实验
src/evaluate.py      评估指标、统计检验、跨生成器 / 规避 / 防御 / 基础率分析
src/visualize.py     报告用图
src/report_tables.py 报告用 LaTeX 表格与数字宏
src/tool/            “去 AI 味”辅助工具原型
src/workflow.py      教师端多模态研判流程
src/usage.py         接口用量与费用汇总
research/            环境探测脚本与参考文献机核脚本
docs/plan.md         实验方案与变更记录
```

## 复现

环境：Python 3.10+，`pip install -r requirements.txt`。编译报告需要 Tectonic（或 XeLaTeX）。

```bash
# 0. 在 .env 中写入 SILICONFLOW_API_KEY=...（只有需要重新调用模型时才要）
# 1. 数据（21.7 MB，经 hf-mirror）
python -m src.data_hc3
# 2. AI 样本（需要接口；已有的原始返回会自动跳过）
python -m src.generate --generator all
# 3. 规避手段（需要接口）
python -m src.evade
# 4. 以下全部离线：整理、打分、评估、图表、报告表格、测试
python run_all.py
# 5. 自训练小模型（CPU 约 40 分钟一个）与依赖它的步骤
python -m src.train_lm --name minizh_a --seed 1 --threads 6 --epochs 4
python -m src.train_lm --name minizh_b --seed 2 --threads 6 --epochs 3
python -m src.lm_scores && python -m src.evaluate && python -m src.watermark
# 6. 报告
cd report && tectonic main.tex
```

工具与流程演示：

```bash
python -m src.tool.diagnose 某篇文章.txt                 # 诊断 + 修改建议
python -m src.tool.diagnose 某篇文章.txt --rewrite --out 记录.json   # 自动改写并生成可披露的改写记录
python -m src.workflow 某篇作业.txt --prevalence 0.2 --process none --oral untested
```

## 数据与许可证

- HC3（Human ChatGPT Comparison Corpus）中文版：Hello-SimpleAI/HC3-Chinese，许可证 CC-BY-SA-4.0。
- 代码：MIT（见 `LICENSE`）。模型生成的文本仅用于检测研究。
