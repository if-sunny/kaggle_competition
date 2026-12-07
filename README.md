# Store Sales 门店销量预测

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
- 模型使用 16 天以上的销量滞后、历史滚动统计、日期、门店、促销、节日和油价。特征生成会先移除验证窗口的销量，真实销量只用于评分。交易量只覆盖历史训练期，本项目未将其作为未来输入。
- CatBoost 拟合 `log1p(sales)`，LightGBM 拟合对数销量与基线之间的差值。恢复到同一个对数尺度后平均两者的预测，再用 `expm1` 转回销量。对数空间 RMSE 与原销量的 RMSLE 等价。
- 促销对照实验可在相同参数下增加 `--no-promo --validate-only --output-dir outputs-no-promo`，再比较同一窗口的 RMSLE，以及各类商品的预测误差。

## Kaggle 提交

在竞赛 Notebook 中添加比赛数据，把 `main.py` 作为脚本带入 Notebook，例如将其内容写入一个以 `%%writefile /kaggle/working/main.py` 开头的代码单元。然后在单独的单元运行下列命令。若数据挂载路径不同，以 Notebook 的 Input 面板为准。

```python
!python /kaggle/working/main.py --data-dir /kaggle/input/competitions/store-sales-time-series-forecasting --output-dir /kaggle/working --folds 0
```

保存并运行版本，在 Notebook 的 Output 中选中 `submission.csv` 并提交比赛。保存 Kaggle 评分及榜单页面供课程报告使用。比赛说明见 [Kaggle Overview](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/overview)。

## GitHub

在 GitHub 新建一个空仓库。在本目录运行以下命令，并将 URL 改为自己的仓库地址：

```powershell
git init -b main
git add -- main.py requirements.txt README.md .gitignore
git diff --cached --stat
git commit -m "Add Store Sales forecasting pipeline"
git remote add origin https://github.com/YOUR-NAME/store-sales-forecasting.git
git push -u origin main
```

本项目的 `.gitignore` 会排除数据、预测输出和本地凭据文件。比赛数据由 Kaggle 提供，复现者可自行下载。首次推送通常需要登录 GitHub。参见 [GitHub 官方指南](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。
