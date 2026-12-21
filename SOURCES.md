# 实验依赖与代码来源

## 数据

比赛数据来自 [Kaggle Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)。请通过比赛页面获取文件并遵守数据使用要求。

## 七网络复现实验

原作者为 rouaanaim，公开笔记本为 [Store Sales – Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts)。七个销量分支、营业概率估计、促销排期修复及固定品类权重来自该笔记本。reference_models 目录保存了拆分后的模块与配置，调整了类名、局部变量和中文注释。上述模型及权重应归于原作者。再发布前请核对原项目许可。

十组种子实验使用笔记本中的模型定义。下载对应版本并放到仓库根目录下的 `参考/store-sales-neural-demand-forecasts.ipynb`。脚本读取源码前会校验 SHA-256，预期值为 `ed2d822f8fd71088dc4ca56b898c5c3d0c98204a332f9f02e9e3ea15f4d794bb`。如校验失败，请检查下载版本和文件内容。

## 课程实验范围

本项目使用生成式 AI 辅助编程。实验工作包括多种子训练与缓存、滚动验证、门控增强、按品类和预测跨度选权、学习及办公用品专项分析，以及时间卷积和门店图网络的对照实验。公开榜 0.36920 对应固定权重七网络的十组种子融合。五种子促销修复实验的公开榜成绩为 0.36912。另一路 `seven.py` 的模型与成绩应分开记录。

## 补充实验顺序

1. 运行 `python extend_seeds.py` 生成 10、15 和 20 组预测以及网络缓存。
2. 运行 `python -m experiments.adaptive` 生成四个历史窗口的首组预测和本地验证表。
3. 前两步完成后可运行 `python -m experiments.school`。历史验证仅评价学习及办公用品，二十组稳健融合的线上结果单独记录。
4. 第一步完成后也可直接运行 `python schedule_experiment.py`。该脚本会先核对十组基线，再输出营业概率、排期修复和联合实验三份预测。
