# Store Sales 门店销量预测

## 七网络复现与多随机种子对照

Kaggle 公开榜 RMSLE 越低越好。用户反馈直接运行 rouaanaim 的 [Store Sales - Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts) 得到 0.36998，上一版 outputs-hybrid 得到 0.37875。两项均为对应提交当时的线上成绩。以下新文件需分别提交后才能获得线上成绩。

在实验作业目录运行：

```powershell
python neural_refit.py
```

此入口依赖本地原版笔记本 `参考/store-sales-neural-demand-forecasts.ipynb` 和原始比赛数据。先校验笔记本版本，再将其中的模型定义写到临时目录。网络架构、训练流程、营业概率模型、促销填补模型和固定品类权重均来自原作者。新增部分负责本地复现、独立随机种子训练、缓存与对数空间融合。课程报告需注明这些来源。

- `outputs-refit/seeds_0/submission.csv` 使用原始种子重新训练七组网络，作为复现对照。不同运行平台可能产生数值差异。
- `outputs-refit/seeds_0_1000/submission.csv` 额外训练七组网络，每个种子加 1000。两组共享营业概率和促销修复结果，先平均条件对数销量，再乘营业概率并还原销量。

中断后可重新执行相同命令。已完成的网络预测按数据与笔记本版本缓存。新增种子可指定 `--offsets 0 1000 2000`。多种子平均用于减小随机波动，不能保证线上误差下降。

## 统一修复促销排期的对照

上一版混合模型只对神经网络修复排期。以下实验使用相同的排期修复规则重新拟合品类树，复用下文的 outputs-promo-repair 全局树和 outputs-neural 神经网络。末窗口 RMSLE 从 0.395302 降至 0.395124，线上成绩待验证。

```powershell
python main.py --model lgbm --rossmann-features --lgbm-by-family --repair-promotions --threads 4 --output-dir outputs-family-fixed
python blend.py --hybrid --family-dir outputs-family-fixed --retail-dir outputs-promo-repair --output-dir outputs-hybrid-fixed
```

上一版混合预测与本地七网络复现预测的对数平方差之和为 322.86，8 月 16 日和 29 日占 50.7%。统一修复后平方差之和降至 187.58。这些数值衡量两种预测之间的差异，真实测试误差以排行榜为准。

## 神经网络与树模型按品类融合

首版混合提交文件为 `outputs-hybrid/submission.csv`。在本目录运行以下命令。本次使用 Windows 的 D:\python\python.exe，以及支持 CUDA 的 PyTorch。默认自动选择 GPU 或 CPU。

```powershell
python main.py --model neural --repair-promotions
python blend.py --hybrid
```

第二条命令需要 outputs-family、outputs-retail-context、outputs-neural 三个目录中的 validation_predictions.csv 和 submission.csv。若缺少前两组本地结果，先按下文分品类和零售特征实验命令复现。三组结果应使用相同的原始数据和默认两个回测窗口。

参考本地笔记本 Store Sales - Neural Demand Forecasts 的联合品类建模、营业概率和零销量分解思路。demand.py 用一个共享网络学习门店营业、营业时各品类成交、成交时对数销量三项。用全店当日总销量大于零近似营业状态。网络按门店同时预测所有品类，特征包括截至预测首日前的 7 日与 28 日历史、8 个同星期观测、与目标促销强度相近的历史销量和已知日历。促销异常沿用本项目的同星期中位数修复规则。每个窗口重新训练两个种子，各 4200 步。

融合时先将全局与分品类 LightGBM 的对数销量等权平均。对每个品类，估计神经预测与树预测之间使历史对数平方误差最小的权重，限制在 0 到 1，并向全局权重收缩。用 7 月 15 至 30 日估计权重，7 月 31 日至 8 月 15 日评估。正式提交时用两个窗口共同重新估计权重。旧模型曾使用这两段数据比较方案，因此这里的结果属于历史回测。

| 末窗口模型 | RMSLE |
|---|---:|
| 两组树模型等权融合 | 0.398076 |
| 神经网络 | 0.405353 |
| 分品类融合神经网络与树模型 | 0.395302 |

outputs-hybrid/weights.csv 分列保存回测和正式提交时的神经网络权重。validation_log_predictions.csv 中的 sales 是原始真实销量，tree、neural 和 hybrid 均为对数销量。测试期 8 月 16 日的全链促销异常缺少同类历史样本，其修复效果仍需线上对照。

## 树模型基线

使用 Corporación Favorita 历史数据，预测未来 16 天每家门店、每个商品类别的日销量。使用 RMSLE 比较历史同星期基线、LightGBM、CatBoost 及两者的等权融合。

## 本地运行

从 [Kaggle Data](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) 下载数据并解压到 `data/store-sales-time-series-forecasting/`，或运行时指定 `--data-dir`。在本目录的 PowerShell 中运行：

```powershell
conda run -n cifar10_env python -m pip install -r requirements.txt
conda run --no-capture-output -n cifar10_env python -u main.py
```

默认进行两段连续、互不重叠的 16 天回测，再用截至 2017 年 8 月 15 日的可用历史重训并预测。模型默认使用最近 660 天内的训练行，同时保留更早的历史用于构造滞后特征。

| 输出 | 用途 |
| --- | --- |
| `outputs/validation_scores.csv` | 各时间窗口、各模型的 RMSLE |
| `outputs/validation_predictions.csv` | 实际值和各模型预测，便于画图和分析商品类别 |
| `outputs/submission.csv` | 与官方样例顺序一致的 `id,sales` 文件 |

默认参数在本地真实数据上的回测结果如下。RMSLE 越低越好。

| 模型 | 2017-07-15 至 07-30 | 2017-07-31 至 08-15 |
| --- | ---: | ---: |
| 同星期基线 | 0.43785 | 0.55292 |
| LightGBM | 0.39250 | 0.44178 |
| CatBoost | 0.40196 | 0.42002 |
| 等权融合 | 0.39420 | 0.42377 |

合并两个窗口后，融合模型的 RMSLE 为 0.40925，低于同星期基线的 0.49872。单个窗口的最优模型各不相同。

首次检查流程可以用一个回测窗口和较少的迭代次数。两段正式回测用于比较模型。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --history-days 120 --iterations 25 --folds 1 --output-dir outputs-smoke
```

如果某个单模型在两段回测中表现更稳，可用 `--model lgbm` 或 `--model catboost` 单独生成提交。参数 `--folds 0` 可在模型确定后跳过回测；`--validate-only` 仅生成验证结果。

已有回测结果时，以下命令只重训融合模型并更新提交文件：

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --folds 0
```

## 模型与实验

- 基线对 21、28、35 和 42 天前同一星期几的对数销量取平均。整个 16 天预测窗口都可以使用这些观测。
- 基础模型使用 16 天以上的销量滞后、历史滚动统计、日期、门店、促销、节日和油价。特征生成会先移除验证窗口的销量，真实销量只用于评分。扩展模型仅使用预测起点及之前的门店交易量。
- CatBoost 拟合 `log1p(sales)`，LightGBM 拟合对数销量与基线之间的差值。恢复到同一个对数尺度后平均两者的预测，再用 `expm1` 转回销量。对数空间 RMSE 与原销量的 RMSLE 等价。
- 促销对照实验可在相同参数下增加 `--no-promo --validate-only --output-dir outputs-no-promo`，再比较同一窗口的 RMSLE，以及各类商品的预测误差。

## Kaggle 提交

优化版将每个 16 天窗口的销量特征统一截断在预测起点，并为 LightGBM 增加提前量、近期销量及可用的同星期销量。回测中，将新版 LightGBM 与原 CatBoost 在对数尺度上各按 50% 融合，两个窗口的 RMSLE 分别为 0.39114、0.41815，合并后为 0.40487。模型选择使用了这两个窗口，榜单成绩需单独验证。

从头复现优化版时，在项目目录依次执行：

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --folds 0
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --folds 0 --output-dir outputs-lightgbm
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --origin-features --folds 0 --output-dir outputs-origin
conda run -n cifar10_env python blend.py
```

最终文件是 `outputs-optimized/submission.csv`。已有同样配置生成的三个输入文件时，直接运行最后一行即可。Kaggle Notebook 上也可运行这套流程，将脚本放在同一目录下并在三次训练中指定同一个比赛数据目录。

### 参考公开方案的扩展实验

- [AndrewMe8211 的 Store Sales 实战](https://blog.csdn.net/weixin_43907802/article/details/122798776) 提供油价前向填充和多表整合思路。本项目已有油价前向填充和按适用范围构造的节假日特征。新增交易量时，按门店取预测起点当天和过去窗口的交易记录。
- [哈密瓜Q 的 Store Sales 实战](https://blog.csdn.net/m0_53062159/article/details/147222220) 提供趋势、周期和残差建模思路。扩展版给原 LightGBM 残差模型加入年周期傅里叶项、近 7 天与近 28 天的销量趋势差。
- [Gert Jacobusse 的 Rossmann 冠军说明](https://www.kaggle.com/competitions/rossmann-store-sales/writeups/gert-model-documentation-1st-place) 按门店、日期和促销条件汇总历史记录。这里对每个门店与商品类别，筛选预测起点前同星期且同促销状态的历史销量，同时加入已知的相邻日促销量。匹配记录较少时，销量估计向原同星期均值收缩。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --article-features --output-dir outputs-articles
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --rossmann-features --output-dir outputs-rossmann
conda run -n cifar10_env python blend.py --candidate-dir outputs-articles --output-dir outputs-articles-blend
conda run -n cifar10_env python blend.py --candidate-dir outputs-rossmann --output-dir outputs-rossmann-blend
```

融合命令使用原版复现步骤里的 `outputs` 和 `outputs-lightgbm`，并保持各版本输出路径独立。在 Kaggle Notebook 里可按同一顺序执行，给每次训练传入相同的 `--data-dir`，最后将选定的 CSV 复制到 `/kaggle/working/submission.csv`。

| 方案 | 7 月 15–30 日 | 7 月 31 日–8 月 15 日 | 合并 RMSLE |
| --- | ---: | ---: | ---: |
| 上一版融合 | 0.39114 | 0.41815 | 0.40487 |
| CSDN 特征 LightGBM | 0.39245 | 0.40732 | 0.39996 |
| CSDN 特征 LightGBM + 原 CatBoost | 0.39316 | 0.40651 | 0.39989 |
| CSDN + Rossmann 特征 LightGBM | 0.39178 | 0.40461 | 0.39825 |
| CSDN + Rossmann 特征 LightGBM + 原 CatBoost | 0.39292 | 0.40515 | 0.39908 |

`outputs-rossmann/submission.csv` 是这一阶段得分最低的单模型提交，也是后续实验的全局基准。

### 按商品类别建模与训练窗口对照

参考[雨迹的 Store Sales 项目笔记](https://zhuanlan.zhihu.com/p/16483071406)，对现有 Rossmann 特征分别试验按商品类别拆分和缩短训练窗口。拆分实验为每个商品类别训练一个 LightGBM，学习该类别跨门店共享的销量规律。窗口实验保留单个全局模型，只选最后 365 天的目标行训练，同时保留更早历史以计算销量滞后特征。两个实验沿用同样的 16 天回测窗口和 RMSLE。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --rossmann-features --lgbm-by-family --threads 4 --output-dir outputs-family
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --rossmann-features --history-days 365 --threads 6 --output-dir outputs-recent
conda run -n cifar10_env python blend.py --reference-dir outputs-rossmann --candidate-dir outputs-recent --output-dir outputs-window-blend
```

### 门店活动与跨门店销量特征

参考 [Store Sales - Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts) 中区分门店营业与销量强度、借用其他门店同品类历史的思路。这里用门店当日至少有一个品类实际售出作为历史活动代理，计算近期活动频率、活动日的商品销量及跨门店品类销量。所有销量统计截至各自的预测起点，模型仍使用 LightGBM。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --retail-context --threads 6 --output-dir outputs-retail-context
conda run -n cifar10_env python blend.py --reference-dir outputs-retail-context --candidate-dir outputs-family --output-dir outputs-family-retail
```

| 方案 | 7 月 15–30 日 | 7 月 31 日–8 月 15 日 | 合并 RMSLE |
| --- | ---: | ---: | ---: |
| 原全局模型，660 天 | 0.39178 | 0.40461 | 0.39825 |
| 全局模型，365 天 | 0.39212 | 0.40671 | 0.39948 |
| 365 天 + 660 天全局模型 | 0.39113 | 0.40439 | 0.39782 |
| 33 个品类模型，660 天 | 0.39993 | 0.40308 | 0.40150 |
| 品类模型 + 原全局模型 | 0.39149 | 0.39860 | 0.39506 |
| 全局模型含门店活动特征 | 0.39050 | 0.40334 | 0.39698 |
| 品类模型 + 全局模型含门店活动特征 | 0.39068 | 0.39808 | 0.39440 |

树模型对照文件为 `outputs-family-retail/submission.csv`。两个窗口均参与模型比较，线上成绩以 Kaggle 实测为准。

### 促销排期异常检查

参考 [Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts) 的两类检测条件，检查全连锁促销数量异常集中，以及单店在前后两天均有促销时出现的孤立全零排期。可选参数 `--repair-promotions` 使用附近同星期几的已知促销排期中位数替换标记值。修正只作用于预测窗口，原始 CSV 和预测起点之前的训练行保留原值。替换时只用促销排期，销量标签不参与。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --retail-context --repair-promotions --threads 6 --output-dir outputs-promo-repair
conda run -n cifar10_env python blend.py --reference-dir outputs-promo-repair --candidate-dir outputs-family --output-dir outputs-family-promo-repair
```

上述命令只替换融合中的全局模型，另一半继续用原商品类别模型，便于对照这项预处理。实验提交文件位于 `outputs-family-promo-repair/submission.csv`。

| 融合方案 | 7 月 15–30 日 | 7 月 31 日–8 月 15 日 | 合并 RMSLE |
| --- | ---: | ---: | ---: |
| 原始促销排期 | 0.390683 | 0.398076 | 0.394397 |
| 修正促销排期 | 0.390563 | 0.397954 | 0.394276 |

两段回测只修正了单店孤立全零排期。测试期还检测到 8 月 16 日全链 54 家门店的异常排期，以及 8 月 29 日一家门店的孤立全零排期。按相同规则扫描 2016 年至训练截止日，未发现全链异常实例，因此本地回测尚未验证全链修正的效果。线上对照时使用同一个品类模型和相同的融合权重。

### 门店活动概率与条件销量实验

开启 `--store-activity-model` 后，全局模型分两步预测。先用 LightGBM 分类器预测门店当天有任一品类产生销量的概率，作为营业活动的代理。分类器使用节假日、历史活动频率和促销排期。开启促销修正时，分类和销量模型使用同一份修正后的排期，避免把已标记的促销缺失误判成停业。然后用活动日训练全局销量模型。最终用活动概率乘以活动日预测的 `log1p(sales)`，再转回销量。品类模型和融合权重沿用促销修正版。参考 [Neural Demand Forecasts](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts)。

```powershell
conda run --no-capture-output -n cifar10_env python -u main.py --model lgbm --store-activity-model --repair-promotions --threads 6 --output-dir outputs-store-activity-repaired
conda run -n cifar10_env python blend.py --reference-dir outputs-store-activity-repaired --candidate-dir outputs-family --output-dir outputs-family-store-activity
```

回测预测文件包含 `p_store_active`，可以按门店和日期检查活动概率。实验提交文件为 `outputs-family-store-activity/submission.csv`。

| 融合方案 | 7 月 15–30 日 | 7 月 31 日–8 月 15 日 | 合并 RMSLE |
| --- | ---: | ---: | ---: |
| 促销修正 | 0.390563 | 0.397954 | 0.394276 |
| 活动分类器使用原始促销初版 | 0.391018 | 0.410452 | 0.400853 |
| 活动分类器也使用修正后的促销 | 0.390993 | 0.398049 | 0.394537 |

原始排期让分类器低估了回测中两家 8 月 1 日正常销售的门店，修正排期消除了这两次严重低估。合并回测仍以仅做促销修正的版本得分最低。

### 在 Kaggle Notebook 生成提交文件

在竞赛 Notebook 中添加比赛数据，用 `%%writefile` 将 `main.py` 和 `blend.py` 保存到 `/kaggle/working/`。然后在单独的单元运行下列命令。若数据挂载路径不同，以 Notebook 的 Input 面板为准。

```python
data_dir = "/kaggle/input/competitions/store-sales-time-series-forecasting"
!python /kaggle/working/main.py --model lgbm --rossmann-features --lgbm-by-family --threads 4 --folds 0 --data-dir {data_dir} --output-dir /kaggle/working/outputs-family
!python /kaggle/working/main.py --model lgbm --retail-context --threads 4 --folds 0 --data-dir {data_dir} --output-dir /kaggle/working/outputs-retail-context
!python /kaggle/working/blend.py --reference-dir /kaggle/working/outputs-retail-context --candidate-dir /kaggle/working/outputs-family --output-dir /kaggle/working
```

保存并运行版本，在 Notebook 的 Output 中选中 `submission.csv` 并提交比赛。保存 Kaggle 评分及榜单页面供课程报告使用。比赛说明见 [Kaggle Overview](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/overview)。

## GitHub

在 GitHub 新建一个空仓库。在本目录运行以下命令，并将 URL 改为自己的仓库地址：

```powershell
git init -b main
git add -- main.py demand.py blend.py requirements.txt README.md .gitignore
git diff --cached --stat
git commit -m "Add Store Sales forecasting pipeline"
git remote add origin https://github.com/YOUR-NAME/store-sales-forecasting.git
git push -u origin main
```

本项目的 `.gitignore` 会排除数据、预测输出和本地凭据文件。比赛数据由 Kaggle 提供，复现者可自行下载。首次推送通常需要登录 GitHub。参见 [GitHub 官方指南](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。
