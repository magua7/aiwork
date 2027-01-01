# 基于开源大模型构建贴合个人口味、高性价比的家乡美食地图（河南开封）

《开源人工智能》课程大作业（题目 3）。陈陆洋，长沙理工大学 计算机与通信工程学院 网安2401班，学号 202408060105。

托管地址：<https://github.com/magua7/aiwork/tree/main/topic3-kaifeng-food-map>（题目 1 在仓库根目录，题目 2 在 `topic2-ai-text-detection/`）。

本目录包含：美食数据集（`data/processed/`、`data/verification/`）、推荐匹配代码（`src/`）、地图可视化结果（`figures/food_map.html`、`figures/fig_poster.png`、`figures/kolors_*.jpg`）、对照实验报告（`report/main.pdf`，根目录下的《开封美食地图_基于开源大模型的个性化推荐与幻觉校验_报告.pdf》是同一文件；源码 `report/*.tex`）、机核参考文献（`report/refs.bib`）。

## 做了什么

1. **数据**：免费公开渠道收集开封门店 —— 携程开封餐厅页的结构化字段（28 家：店名、地址、人均、评分、菜品）与公开探店文章抽取（30 家），合并去重后 **58 家门店**、**36 个开封菜品 / 特产**条目（18 个有维基百科史实）；逐条记录来源链接与原文片段，地址 / 价格分“A 多源互证 / B 单一来源 / C 仅片区 / H 人工核验”四级；坐标分门店 / 门牌 / 街道 / 片区四档；不含电话等个人信息。附一张给本地人填写的《人工核验表》。
2. **推荐**：免费模型（GLM-Z1-9B 文本、bge-m3 向量、bge-reranker-v2-m3 重排）实现“硬约束过滤 → 向量召回 → 重排 → LLM 重排与理由 → 反网红化排序”；在 10 个合成口味画像上对照 6 种方法（规则 / 纯向量 / 向量+重排 / 纯 LLM / 融合 / 融合+反网红化）。
3. **地图与文化**：folium 交互地图（58 家门店、推荐层、一日五站路线、弹窗含核验等级与来源）、matplotlib 静态海报、OSRM 步行路线、Kolors 水彩插画（标注“AI 生成”）、可追溯到资料的菜品 / 片区人文介绍。
4. **幻觉风险与校验**：盲测 / 有依据 / 自洽性 / 名单式四组实验（地址、人均、招牌菜），一个校验器（价格范围、街道词典、字段完整性）与校验方案。

## 如实说明

- 所有模型都是硅基流动上的**免费模型**（GLM-Z1-9B-0414、bge-m3、bge-reranker-v2-m3、Kolors），接口花费 0 元；没有下载任何模型权重；Key 只在 `.env`（已 git-ignore）。
- 门店与价格来自**公开网页**（携程餐厅页、探店文章）的字段，是平台 / 网友报告值，不是实地核验；抓取日期 2027-01-01，可能过期。每条都在 `sources` / `evidence` 里保留链接与原文片段。
- 开封在 OpenStreetMap 上几乎没有餐饮 POI（全市 23 个），所以 OSM 只用来做街道词典（474 条）与地标；地图底图 © OpenStreetMap contributors、© CARTO。
- 数据里没有 H 级（人工核验）条目：核验表已生成，填写结果尚未收回。
- 口味属性表与 10 个画像是作者整理的“属性真值”，不是真人用户研究。
- 实验脚本与报告草稿由 AI 助手协助完成，数据与图表由脚本从输出文件生成。

## 目录

```
src/config.py          路径与模型配置（全部免费模型）
src/llm.py             OpenAI 兼容客户端：对话 / 向量 / 重排 / 文生图（原始返回落盘）
src/search_harvest.py  360 搜索结果采集（低频、带缓存；遇验证即停）
src/discover.py / discover2.py / candidates.py   候选门店发现与店名抽取
src/ctrip.py           携程开封餐厅页结构化字段采集
src/articles.py        探店文章抓取与门店抽取
src/wiki.py / wiki_dishes.py / dishes.py         维基史实、CC 图片与菜品目录
src/osm_ref.py         OSM 街道词典与地标
src/geocode.py         Nominatim 地理编码
src/build_dataset.py   合并 / 清洗 / 去重 / 脱敏 / 核验分级 / 坐标
src/tastes.py / personas.py   口味属性表与 10 个合成画像
src/dataset.py         合成最终数据集 dataset.json
src/recommend.py       6 种推荐方法与对照评估
src/hallucination.py   幻觉实验 E1–E4 与校验器
src/culture.py         菜品 / 片区人文介绍 + 事实核查
src/maps.py            OSRM 路线、folium 地图、静态海报、Kolors 插画
src/report_tables.py   报告表格与数字宏
src/verify_sheet.py / apply_verification.py  人工核验表生成与回收
research/verify_refs.py  参考文献机核（Crossref / arXiv / 网页）
docs/plan.md           实验方案与变更记录
```

## 复现

```bash
pip install -r requirements.txt
# 在 .env 写入 SILICONFLOW_API_KEY=...（只用免费模型）
python -m src.osm_ref && python -m src.wiki_dishes
python -m src.build_dataset && python -m src.dataset
python -m src.recommend && python -m src.hallucination && python -m src.culture
python -m src.maps && python -m src.report_tables
python -m src.verify_sheet          # 生成《人工核验表》；填完运行 python -m src.apply_verification
pytest -q tests
cd report && tectonic main.tex
```

## 数据与许可

- OpenStreetMap 数据 © OpenStreetMap contributors，ODbL 1.0；底图 © CARTO。
- 维基百科文本与图片 CC BY-SA（在文化卡中标注条目与许可）。
- 携程与探店文章仅抽取事实字段并标注来源，供课程研究、非商业使用。
- 代码：MIT（见 `LICENSE`）。
