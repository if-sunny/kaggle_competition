# Store Sales 门店销量预测

北京邮电大学《模式识别与机器学习》课程作业 · [Kaggle 比赛页面](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

用截至 2017 年 8 月 15 日的销售记录，预测厄瓜多尔 Favorita 超市接下来 16 天的销量。54 家门店、33 个品类，每次提交共 28,512 条预测。评价指标是 RMSLE，越低越好。

## 实验过程

下图按时间倒序展示了六次早期提交。从下往上看，公开榜 RMSLE 从 0.41390 降到了 0.36932。

![Kaggle 早期提交记录，最近一次得分为 0.36932](docs/images/submissions.jpg)

### 促销数据里的两个异常

数据表里的 `onpromotion` 记录一家门店当天某个品类有多少种商品在促销。检查测试集时发现了两种情况。

- **8 月 16 日**，54 家门店的促销商品数合计为 30,539，比此前八个星期三的中位数高约 57%。同一品类在各店的促销数量也比平时更接近。两项特征同时出现，程序就把当天的全店数据标为可疑。这也可能是一次统一促销，仅凭这些记录无法判断。
- **8 月 29 日**，8 号店的 33 个品类都有记录，促销商品数却全部为 0。前一天合计为 171，后一天为 448。即使当天确实没有商品打折，门店仍可能按原价销售。

因此，模型单独估计门店营业概率，保留原始促销记录作为判断依据之一。预测销量时，再用五组随机种子分别估计可疑日期的促销商品数，在对数空间取平均后还原、取整。

## 实验结果

公开榜最好成绩是 **0.36912**，对应 `submission_promo5.csv`。

固定十组销量种子和营业概率模型后，把促销修复从一组种子改为五组，公开榜误差从 0.36920 降到了 0.36912。

<details>
<summary>各次提交的公开榜成绩</summary>

| 实验方案 | 公开榜 RMSLE ↓ |
|---|---:|
| 七网络单组种子 | 0.36998 |
| 2 组种子 | 0.36988 |
| 5 组种子 | 0.36932 |
| 10 组种子 | 0.36920 |
| 15 组种子 | 0.36928 |
| 20 组种子 | 0.36934 |
| 门控增强，10 组种子 | 0.36928 |
| 学习及办公用品稳健融合 | 0.36920 |
| 学习及办公用品截尾均值 | 0.36921 |
| **10 组销量种子 + 5 组促销修复种子** | **0.36912** |

</details>

## 运行

建议使用 Python 3.10 或更高版本。在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

下载[比赛数据](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)，将以下六个文件放入 `data/store-sales-time-series-forecasting/`。

```text
train.csv               test.csv
stores.csv              oil.csv
holidays_events.csv     sample_submission.csv
```

使用历史交易量特征时还需放入 `transactions.csv`。

### 先跑一次基线

```bash
python main.py --model baseline --folds 1 --output-dir outputs-baseline
```

检查 `outputs-baseline/validation_scores.csv`。在 2017 年 7 月 31 日至 8 月 15 日的历史窗口，同星期基线的本地 RMSLE 约为 0.55292。这个分数只用于核对运行结果。

### 复现最佳提交

按[依赖说明](SOURCES.md)准备指定版本的笔记本，依次运行下面两条命令。

```bash
python neural_refit.py --offsets 0 1000 2000 3000 4000 5000 6000 7000 8000 9000
python schedule_experiment.py
```

第一步训练十组销量模型，第二步比较营业概率和促销修复的不同组合。两步都能复用已经完成的网络预测。结果在 `outputs-schedule/<版本目录>/` 下。

| 文件 | 五种子融合用在哪一步 |
|---|---|
| `submission_promo5.csv` | 促销排期修复 |
| `submission_open5.csv` | 营业概率估计 |
| `submission_both5.csv` | 两者都用 |

## 其他实验

- `python extend_seeds.py` 将销量种子扩到 15 组、20 组。这两次的公开榜误差都高于十组。
- [对照实验](experiments/README.md) 包括门控网络、时间卷积、门店图网络和学习及办公用品专项预测。
- [模型模块](reference_models/) 存放可单独调试的模型与品类权重。数据、训练缓存和生成的提交文件留在本地。
