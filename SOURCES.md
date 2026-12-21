# 实验依赖与代码来源

## 数据

比赛数据来自 [Kaggle Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)。请通过比赛页面获取文件并遵守数据使用要求。

## 课程实验范围

本项目使用生成式 AI 辅助编程。实验工作包括多种子训练与缓存、滚动验证、门控增强、按品类和预测跨度选权、学习及办公用品专项分析，以及时间卷积和门店图网络的对照实验。公开榜 0.36920 对应固定权重七网络的十组种子融合。五种子促销修复实验的公开榜成绩为 0.36912。另一路 `seven.py` 的模型与成绩应分开记录。

## 补充实验顺序

1. 运行 `python extend_seeds.py` 生成 10、15 和 20 组预测以及网络缓存。
2. 运行 `python -m experiments.adaptive` 生成四个历史窗口的首组预测和本地验证表。
3. 前两步完成后可运行 `python -m experiments.school`。历史验证仅评价学习及办公用品，二十组稳健融合的线上结果单独记录。
4. 第一步完成后也可直接运行 `python schedule_experiment.py`。该脚本会先核对十组基线，再输出营业概率、排期修复和联合实验三份预测。
