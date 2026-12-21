# 对照实验

在仓库根目录运行。原来放在根目录的实验脚本已移到这里，例如旧命令 `python adaptive.py` 现在写成 `python -m experiments.adaptive`，参数不变。

| 命令 | 目的 |
|---|---|
| `python -m experiments.adaptive` | 比较固定权重、品类权重与分时段权重 |
| `python -m experiments.adaptive --promo-check` | 模拟全链和单店促销排期缺失 |
| `python -m experiments.hybrid_nine` | 在十六天滚动窗口中选择 TCN 和图网络的权重 |
| `python -m experiments.upgrade` | 比较门控增强前后的五组、十组预测 |
| `python -m experiments.school` | 只调整学习及办公用品的 864 条预测 |
| `python -m experiments.blend --help` | 查看树模型和神经网络融合所需的预测文件 |

品类专项实验需要先运行 `python extend_seeds.py` 和 `python -m experiments.adaptive`。下方七网络和九网络是另一组对照实验，与首页的最佳提交分开评估。

## 九网络扩展实验

按照下文准备数据和依赖后执行 `python -m experiments.nine`。自动复用或补训七网络，并加入读取过去84天销量、促销和营业状态的因果时间卷积网络，以及根据城市、地区、门店类型和聚类编号构图的门店图网络。图网络只用静态信息定义边，在同一日期同一品类内传播信息。

在 outputs-nine 下查看训练步数以 _4200 结尾的目录。validation.csv 比较七网络、分别加入时间卷积或图网络的八网络、九网络，以及各自的残差修正。先按最后两个验证窗口选择七网络基线，新增组合必须两个窗口都优于基线才能入选。submission_nine.csv 为九网络直接平均，submission.csv 为推荐方案，两者可能相同。若只检查流程可运行 `python -m experiments.nine --steps 2 --extra-steps 2 --days 100`，测试结果不要提交。

## 七网络基础实验

使用 Python 3.10 或更高版本。执行 `python -m pip install numpy pandas torch`。将比赛的 train.csv、test.csv、stores.csv、holidays_events.csv 和 sample_submission.csv 放在仓库根目录的 data/store-sales-time-series-forecasting 目录下，运行 `python -m experiments.seven`。无需下载其他笔记本或预测。

seven.py 负责训练、滚动验证和融合，demand.py 提供历史特征、联合需求网络、窗口门控网络及训练逻辑，experts.py 负责分组修正。默认三个历史窗口加一次正式训练，共训练 28 次，输出到 outputs-seven。相同输入和配置可续跑。先运行 `python -m experiments.seven --steps 10 --days 100` 可检查环境，此时成绩不代表完整模型。

DemandNet 拆分营业、售出和销量，WindowGate 学习历史窗口比例。其余五个网络共享输入和残差输出结构，分别通过乘积、全店池化、品类注意力、跨尺度 GRU 和促销门控建模。各模型独立初始化和训练。用全店销量大于零近似营业，可能误判真实营业状态。

先平均七个对数预测，再按预测远近、销量稀疏性和促销偏离程度分成八组。使用之前窗口的残差学习相似日与跨店趋势的非负系数，总和不超过 0.4。首窗仅积累误差。后两窗均有改善才采用修正，否则保留均值。validation.csv 给出各网络和融合的 RMSLE，越低越好。weights.csv 记录系数。submission.csv 为推荐提交。方案选择用过的回测结果不能代替最终独立测试。

研究思路参考 rouaanaim 的 [Store Sales - Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts)。本实现由生成式 AI 辅助编写，代码不加载该笔记本或其参数。参考方案的线上分数不属于本实现。
