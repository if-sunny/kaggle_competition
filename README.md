# 零售门店销量预测

北京邮电大学 ·《模式识别与机器学习》课程作业

[比赛主页](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) · [比赛数据](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) · [实验运行说明](课程版说明.md)

项目研究如何利用历史销量、促销排期和日历信息，预测厄瓜多尔 Favorita 超市未来 16 天的商品需求。预测覆盖 **54 家门店、33 个商品品类，共 28,512 条记录**。目前最佳 Kaggle 公开榜 RMSLE 为 **0.36912**。

## 研究问题

零售商需要在补货前确定每家门店的订货量。销量低估可能导致缺货，高估则会增加库存和损耗。这个项目关注三个与补货决策相关的问题。

- **零销量从哪里来？** 用门店当天是否有商品售出近似营业状态，分别估计营业概率、品类售出概率和售出后的销量。
- **促销排期缺失如何处理？** 在历史窗口中模拟全链和单店的排期缺失，比较同星期中位数与神经网络修复方法。
- **增加模型能否持续改善预测？** 改变随机种子数量，引入时间卷积与门店图网络，并通过滚动回测比较融合前后的误差。

## 数据与评价

历史销量截至 2017 年 8 月 15 日，预测期为 8 月 16 日至 31 日。每条预测由日期、门店和品类确定，提交文件按比赛模板的 `id` 排列。

本地验证按时间顺序划分连续的 16 天窗口。每个窗口只使用起点之前的真实销量，允许使用预测期已知的日历和促销信息。评价指标 RMSLE 越低越好。

$$
\mathrm{RMSLE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left[\ln(1+\hat{y}_i)-\ln(1+y_i)\right]^2}
$$

该指标衡量对数销量误差。若要评估实际补货收益，还需结合库存、采购成本和缺货成本。

## 实验结果

同星期基线在 2017 年 7 月 31 日至 8 月 15 日的本地回测 RMSLE 为 0.55292。下表记录 Kaggle 公开榜成绩。各脚本生成的 `validation.csv` 或 `validation_scores.csv` 用于本地比较，验证日期及覆盖品类可能不同。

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

十组种子相较单组降低了 0.00078。继续增加至十五组和二十组，误差均有所回升。品类专项稳健融合只改变了学习及办公用品的 864 条预测，在榜单显示精度下与十组方案持平。固定十组销量种子与单种子营业概率后，将促销排期修复从一组种子扩展到五组，公开榜误差进一步降低了 0.00008。

## 快速运行

在仓库根目录使用 Python 3.10 或更高版本安装依赖。

```bash
python -m pip install -r requirements.txt
```

将比赛数据解压至以下目录，保留文件名。

```text
data/store-sales-time-series-forecasting/
├── train.csv
├── test.csv
├── stores.csv
├── holidays_events.csv
├── oil.csv
├── transactions.csv
└── sample_submission.csv
```

先运行同星期基线，检查数据读取、历史回测和提交文件生成。

```bash
python main.py --model baseline --folds 1 --output-dir outputs-baseline
```

运行后可在 `outputs-baseline/` 查看回测指标、逐行预测和 `submission.csv`。模型对照实验可分别运行以下命令。

```bash
python main.py --model ensemble --folds 2 --output-dir outputs-trees
python main.py --model neural --gated --repair-promotions --folds 2
python seven.py
python nine.py
```

### 复现十组种子实验

按[实验依赖说明](SOURCES.md)准备指定版本的笔记本，再运行以下命令。首次训练需要完成 70 次销量网络拟合，中断后可用同一命令续跑。

```bash
python neural_refit.py --offsets 0 1000 2000 3000 4000 5000 6000 7000 8000 9000
```

最终预测文件位于 `outputs-refit/seeds_0_1000_2000_3000_4000_5000_6000_7000_8000_9000/submission.csv`。硬件和依赖版本可能影响复现结果。此实验与 `seven.py` 使用不同的网络结构和融合方法。

### 复现最佳提交

完成上面的十组训练后，在同一目录运行以下命令。第一条命令复用十组缓存并生成校验用的基线文件，同时会补齐十五组和二十组实验。

```bash
python extend_seeds.py
python schedule_experiment.py
```

最佳文件为 `outputs-schedule/<版本目录>/submission_promo5.csv`。它对五组修复结果取对数均值，还原并取整后重新训练销量网络。另两个文件 `submission_open5.csv` 和 `submission_both5.csv` 分别用于营业概率融合与联合实验。

## 实验入口

| 脚本 | 用途 |
|---|---|
| `main.py`、`demand.py` | 特征工程、树模型、多任务需求预测与多窗口门控 |
| `seven.py`、`experts.py` | 七个网络的对照实验、相似日与跨店趋势残差修正 |
| `nine.py` | 对比 TCN、门店图网络及两者联合加入后的效果 |
| `neural_refit.py`、`extend_seeds.py` | 多种子训练、缓存与对数空间融合 |
| `adaptive.py`、`hybrid_nine.py` | 分品类、分预测时段选权与混合网络验证 |
| `upgrade.py` | 比较门控增强前后的五组、十组预测 |
| `school.py` | 学习及办公用品专项回测与稳健融合 |
| `schedule_experiment.py` | 分别测试促销修复、营业概率五种子融合及组合方案 |
| `blend.py` | 树模型与神经网络的预测融合 |

比赛数据、训练缓存和生成的预测文件均保存在本地。
